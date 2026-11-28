#!/usr/bin/env python3
"""compute — browser CPU/GPU benchmark: static site + leaderboard API. Python standard library only.

  GET  /                  static files from SITE_DIR
  GET  /api/results       leaderboard  ?sort=overall|cpu_single|cpu_multi|memory|wasm|gpu  &limit=1..200  &device=<substring>  &duration=30..300
  POST /api/results       submit one run (JSON, <= 16 KB); server recomputes "overall" from the category scores
  GET  /healthz

Client IP (for rate limits only, never stored): right-most X-Forwarded-For entry. Run it behind a reverse proxy/CDN
whose last XFF entry is the real client (the proxy must not append its own hop after it); a spoofed client XFF then
only goes in front and is ignored. Without a proxy the TCP peer address is used.
"""
import hashlib, json, math, os, re, sqlite3, threading, time, mimetypes
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

SITE_DIR = Path(os.environ.get("SITE_DIR", Path(__file__).resolve().parent.parent / "site")).resolve()
DB_PATH = os.environ.get("DB_PATH", "/data/compute.db")
PORT = int(os.environ.get("PORT", "8080"))
MAX_BODY = 16 * 1024
MAX_ROWS = 200_000
CATEGORIES = ("cpu_single", "cpu_multi", "memory", "wasm", "gpu")
SORTS = ("overall",) + CATEGORIES
DURATIONS = range(30, 301, 30)  # selectable test time, seconds
LIMITS = ((3600, 12), (86400, 60))  # per client IP: 12 an hour, 60 a day
CSP = ("default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; style-src 'self'; "
       "img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


def site_version():
    """Content hash of the whole site. Text files are served with __V__ replaced by it, so every asset URL
    (app.js?v=…, the worker, gpu.js, kernel.wasm) changes on each deploy: no browser or CDN cache (some CDNs force
    a long browser TTL on .js whatever the origin says) can ever mix old and new files."""
    h = hashlib.sha256()
    for f in sorted(p for p in SITE_DIR.rglob("*") if p.is_file()):
        h.update(f.relative_to(SITE_DIR).as_posix().encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:12]


VERSION = site_version()
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".js")
_db_lock = threading.Lock()
_rl_lock = threading.Lock()
_hits: dict[str, list[float]] = {}


def db():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with _db_lock, db() as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("""CREATE TABLE IF NOT EXISTS results (
            id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL NOT NULL,
            name TEXT NOT NULL, device TEXT NOT NULL, browser TEXT NOT NULL, gpu_name TEXT NOT NULL,
            cores INTEGER NOT NULL, ua TEXT NOT NULL,
            overall REAL, cpu_single REAL, cpu_multi REAL, memory REAL, wasm REAL, gpu REAL,
            details TEXT NOT NULL)""")
        if "duration" not in [r[1] for r in con.execute("PRAGMA table_info(results)")]:
            con.execute("ALTER TABLE results ADD COLUMN duration INTEGER NOT NULL DEFAULT 0")  # 0 = before 2026-11-27 (~20-40 s)
        for c in SORTS:
            con.execute(f"CREATE INDEX IF NOT EXISTS ix_{c} ON results({c} DESC)")


def clean_text(v, n):
    if not isinstance(v, str): return ""
    v = re.sub(r"[\x00-\x1f\x7f​-‏‪-‮⁦-⁩]", "", v).strip()
    return v[:n]


def score(v):
    if v is None: return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not (0 < v < 1e6):
        raise ValueError("bad score")
    return round(float(v), 1)


def validate(p):
    if not isinstance(p, dict): raise ValueError("body must be a JSON object")
    sc = p.get("scores")
    if not isinstance(sc, dict): raise ValueError("scores missing")
    cats = {c: score(sc.get(c)) for c in CATEGORIES}
    present = [v for v in cats.values() if v is not None]
    if len(present) < 3: raise ValueError("run at least 3 categories")
    overall = round(math.exp(sum(math.log(v) for v in present) / len(present)), 1)
    duration = p.get("duration")
    if isinstance(duration, bool) or duration not in DURATIONS: raise ValueError("duration must be 30-300 s in 30 s steps")
    cores = p.get("cores")
    if isinstance(cores, bool) or not isinstance(cores, int) or not 1 <= cores <= 512: cores = 0
    details = p.get("details", {})
    details = json.dumps(details if isinstance(details, dict) else {}, separators=(",", ":"), allow_nan=False)
    if len(details) > 8000: raise ValueError("details too large")
    return dict(name=clean_text(p.get("name"), 24) or "anonymous", device=clean_text(p.get("device"), 60) or "unknown",
                browser=clean_text(p.get("browser"), 40) or "unknown", gpu_name=clean_text(p.get("gpu_name"), 80),
                cores=cores, duration=duration, overall=overall, details=details, **cats)


def rate_ok(ip):
    now = time.time()
    with _rl_lock:
        if len(_hits) > 50_000: _hits.clear()
        h = [t for t in _hits.get(ip, []) if now - t < LIMITS[-1][0]]
        if any(sum(1 for t in h if now - t < win) >= n for win, n in LIMITS):
            _hits[ip] = h
            return False
        h.append(now)
        _hits[ip] = h
        return True


def row_out(r):
    d = {k: r[k] for k in ("id", "name", "device", "browser", "gpu_name", "cores", "duration", "overall") + CATEGORIES}
    d["created"] = time.strftime("%Y-%m-%d", time.gmtime(r["created"]))
    return d


class H(BaseHTTPRequestHandler):
    server_version = "compute"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):  # path + status only; no client IPs in logs
        pass

    def client_ip(self):
        xff = self.headers.get("X-Forwarded-For", "")
        parts = [x.strip() for x in xff.split(",") if x.strip()]
        return parts[-1] if parts else self.client_address[0]

    def send(self, code, body, ctype="application/json; charset=utf-8", cache="no-store", extra=None):
        if isinstance(body, (dict, list)): body = json.dumps(body, separators=(",", ":")).encode()
        elif isinstance(body, str): body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        for k, v in (extra or {}).items(): self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD": self.wfile.write(body)

    def do_HEAD(self): self.do_GET()

    def do_GET(self):
        u = urlsplit(self.path)
        if u.path == "/healthz": return self.send(200, "ok\n", "text/plain")
        if u.path == "/api/results": return self.list_results(parse_qs(u.query))
        if u.path.startswith("/api/"): return self.send(404, {"error": "not found"})
        rel = u.path.lstrip("/") or "index.html"
        f = (SITE_DIR / rel).resolve()
        if not f.is_relative_to(SITE_DIR) or not f.is_file():
            return self.send(404, "not found\n", "text/plain")
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/json": ctype += "; charset=utf-8"
        # no-cache + ETag: browsers revalidate every load (cheap 304), so a deploy never mixes old and new files.
        st = f.stat()
        etag = f'"{VERSION}-{st.st_mtime_ns:x}-{st.st_size:x}"'
        if etag in [t.strip() for t in self.headers.get("If-None-Match", "").split(",")]:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            return
        body = f.read_bytes()
        if f.suffix in (".html", ".js", ".css"): body = body.replace(b"__V__", VERSION.encode())
        self.send(200, body, ctype, "no-cache", extra={"ETag": etag})

    def list_results(self, q):
        sort = q.get("sort", ["overall"])[0]
        if sort not in SORTS: sort = "overall"
        try: limit = max(1, min(200, int(q.get("limit", ["100"])[0])))
        except ValueError: limit = 100
        dev = clean_text(q.get("device", [""])[0], 30)
        where, args = f"WHERE {sort} IS NOT NULL", []
        if dev:
            where += " AND (device LIKE ? ESCAPE '\\' OR gpu_name LIKE ? ESCAPE '\\')"
            pat = "%" + re.sub(r"([%_\\])", r"\\\1", dev) + "%"
            args += [pat, pat]
        try: dur = int(q.get("duration", ["0"])[0])
        except ValueError: dur = 0
        if dur in DURATIONS:
            where += " AND duration = ?"
            args.append(dur)
        with db() as con:
            rows = con.execute(f"SELECT * FROM results {where} ORDER BY {sort} DESC, id LIMIT ?", (*args, limit)).fetchall()
            total = con.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        self.send(200, {"sort": sort, "total": total, "results": [row_out(r) for r in rows]}, cache="no-store")

    def do_POST(self):
        if urlsplit(self.path).path != "/api/results": return self.send(404, {"error": "not found"})
        if "application/json" not in self.headers.get("Content-Type", ""):
            return self.send(415, {"error": "send application/json"})
        try: n = int(self.headers.get("Content-Length", "-1"))
        except ValueError: n = -1
        if not 0 < n <= MAX_BODY:
            self.close_connection = True
            return self.send(413, {"error": "body too large or missing"})
        raw = self.rfile.read(n)
        try: rec = validate(json.loads(raw))
        except (ValueError, UnicodeDecodeError) as e: return self.send(400, {"error": str(e)})
        if not rate_ok(self.client_ip()):
            return self.send(429, {"error": "too many submissions, try again later"}, extra={"Retry-After": "3600"})
        rec["ua"] = clean_text(self.headers.get("User-Agent", ""), 300)
        rec["created"] = time.time()
        cols = list(rec)
        with _db_lock, db() as con:
            if con.execute("SELECT COUNT(*) FROM results").fetchone()[0] >= MAX_ROWS:
                return self.send(503, {"error": "leaderboard full"})
            cur = con.execute(f"INSERT INTO results ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                              [rec[c] for c in cols])
            rid = cur.lastrowid
            rank = con.execute("SELECT COUNT(*) FROM results WHERE overall > ?", (rec["overall"],)).fetchone()[0] + 1
            total = con.execute("SELECT COUNT(*) FROM results").fetchone()[0]
        self.send(201, {"id": rid, "overall": rec["overall"], "rank": rank, "total": total})


def main():
    init_db()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), H)
    srv.daemon_threads = True
    print(f"compute listening on :{PORT}, site {SITE_DIR} (version {VERSION}), db {DB_PATH}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
