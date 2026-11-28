"""Run: python3 -m unittest discover -s tests   (starts the server on a random port with a temp DB)."""
import json, os, socket, sys, tempfile, threading, time, unittest, urllib.request, urllib.error
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
os.environ["DB_PATH"] = os.path.join(tempfile.mkdtemp(), "t.db")
os.environ["SITE_DIR"] = str(ROOT / "site")
sys.path.insert(0, str(ROOT / "app"))
import server  # noqa: E402

def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p

class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server.init_db()
        cls.port = free_port()
        cls.srv = server.ThreadingHTTPServer(("127.0.0.1", cls.port), server.H)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
    @classmethod
    def tearDownClass(cls): cls.srv.shutdown()

    def req(self, path, body=None, ip="1.1.1.1", ctype="application/json"):
        data = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data, method="POST" if data is not None else "GET",
                                   headers={"Content-Type": ctype, "X-Forwarded-For": f"9.9.9.9, {ip}"})
        try:
            with urllib.request.urlopen(r) as x: return x.status, x.read(), x.headers
        except urllib.error.HTTPError as e: return e.code, e.read(), e.headers

    def good(self, **kw):
        b = {"name": "me", "device": "Mac", "browser": "Safari 26", "cores": 8, "duration": 60,
             "scores": {"cpu_single": 1000, "cpu_multi": 4000, "memory": 1000, "wasm": None, "gpu": 2000}, "details": {"x": 1}}
        b.update(kw); return b

    def test_static_and_headers(self):
        c, body, h = self.req("/")
        self.assertEqual(c, 200); self.assertIn(b"compute", body)
        self.assertNotIn(b"__V__", body); self.assertIn(f"app.js?v={server.VERSION}".encode(), body)
        self.assertIn(f"gpu.js?v={server.VERSION}".encode(), self.req("/app.js")[1])
        self.assertIn("wasm-unsafe-eval", h["Content-Security-Policy"])
        self.assertEqual(self.req("/kernel.wasm")[2]["Content-Type"], "application/wasm")
        etag = h["ETag"]; self.assertEqual(h["Cache-Control"], "no-cache")
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/", headers={"If-None-Match": etag})
        try: code = urllib.request.urlopen(r).status
        except urllib.error.HTTPError as e: code = e.code
        self.assertEqual(code, 304)
        self.assertEqual(self.req("/../app/server.py")[0], 404)
        self.assertEqual(self.req("/%2e%2e/app/server.py")[0], 404)

    def test_submit_and_list(self):
        c, body, _ = self.req("/api/results", self.good(name="<b>x</b>‮"), ip="2.2.2.2")
        self.assertEqual(c, 201, body)
        j = json.loads(body)
        self.assertAlmostEqual(j["overall"], 1681.8, places=1)  # geomean(1000,4000,1000,2000)
        rows = json.loads(self.req("/api/results?sort=gpu")[1])["results"]
        self.assertTrue(any(r["name"] == "<b>x</b>" for r in rows))  # stored as text; page renders with textContent
        self.assertEqual(json.loads(self.req("/api/results?sort=evil;drop")[1])["sort"], "overall")
        self.assertEqual(self.req("/api/results", self.good(name="long", duration=300), ip="2.2.2.2")[0], 201)
        only300 = json.loads(self.req("/api/results?duration=300")[1])["results"]
        self.assertEqual([r["name"] for r in only300], ["long"]); self.assertEqual(only300[0]["duration"], 300)

    def test_rejects(self):
        ip = "3.3.3.3"
        for bad in [self.good(scores={"cpu_single": 1, "gpu": 2}), self.good(scores={"cpu_single": -1, "cpu_multi": 1, "memory": 1}),
                    self.good(scores={"cpu_single": 1e9, "cpu_multi": 1, "memory": 1}), self.good(scores={"cpu_single": True, "cpu_multi": 1, "memory": 1}),
                    self.good(duration=45), self.good(duration=600), self.good(duration=None), [1, 2]]:
            self.assertEqual(self.req("/api/results", bad, ip=ip)[0], 400, bad)
        self.assertEqual(self.req("/api/results", b"x" * 20000, ip=ip)[0], 413)
        self.assertEqual(self.req("/api/results", b"{}", ip=ip, ctype="text/plain")[0], 415)

    def test_rate_limit_uses_last_xff(self):
        codes = [self.req("/api/results", self.good(), ip="4.4.4.4")[0] for _ in range(13)]
        self.assertEqual(codes[:12], [201] * 12); self.assertEqual(codes[12], 429)
        self.assertEqual(self.req("/api/results", self.good(), ip="5.5.5.5")[0], 201)

if __name__ == "__main__": unittest.main()
