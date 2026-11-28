# compute

A browser CPU & GPU benchmark made for Safari (macOS, iPhone, iPad), with a small leaderboard server.
Everything is measured in the browser; only submitted scores go to the server.

## Tests

| Category | What | Unit |
|---|---|---|
| CPU single-core | integer (xorshift), float (Mandelbrot), SHA-256, sort 100k doubles — one Web Worker, at most 30 s | M ops/s, M iter/s, MB/s, M elem/s |
| CPU multi-core | the same four tests in one Worker per thread at once; thread count found automatically (Safari reports a rounded `hardwareConcurrency`) | sum |
| Memory | write / read / copy of 32 MB typed arrays | GB/s |
| WebAssembly SIMD | f32x4 multiply-add throughput, hand-encoded module (`build_wasm.py`), scalar shown for comparison | GFLOPS |
| GPU | WebGPU FMA peak + 1024×1024 tiled matrix multiply (with a correctness check), WebGL2 shader ALU + fill rate | GFLOPS, Gpixel/s |

**Test time** is selectable from 30 s to 5 min. Each step gets a share of the time left, so a run ends on time;
single-core is capped at 30 s and the rest of a longer run goes to multi-core. Short runs show burst speed, long runs
sustained (thermally throttled) speed, so the leaderboard stores and filters by test time.

**Scores**: geometric mean of measured ÷ fixed reference × 1000 per category (references in `site/app.js` `REF` —
never change them, or old results stop being comparable). Overall = geometric mean of the categories run; the server
recomputes it. A run during which the page was hidden is not submitted (browsers throttle hidden pages).

## Run it

Python 3.11+ standard library only, no build step (`site/kernel.wasm` is committed; `python3 build_wasm.py` regenerates it).

```bash
python3 -m unittest discover -s tests
DB_PATH=./compute.db PORT=8080 python3 app/server.py     # http://localhost:8080
```

Environment: `SITE_DIR` (default `./site`), `DB_PATH` (SQLite file, default `/data/compute.db`), `PORT` (8080).

## API

- `GET /api/results?sort=overall|cpu_single|cpu_multi|memory|wasm|gpu&limit=1..200&device=<text>&duration=30..300`
- `POST /api/results` — JSON ≤ 16 KB: `name`, `device`, `browser`, `gpu_name`, `cores`, `duration` (30–300, step 30),
  `scores` (at least 3 categories, each 0–1e6), `details`. Rate limit per client IP: 12/hour, 60/day (in memory).
- `GET /healthz`

Stored per result: name, device, browser, GPU name, thread count, test time, scores, details, user-agent.
Client IPs are neither stored nor logged.

## Deploying

Any host that runs Python works; put it behind HTTPS. Notes:

- The client IP used for rate limits is the **right-most** `X-Forwarded-For` entry, so the proxy in front must pass the
  client's address as the last entry (not append its own hop after it).
- Static files are sent with `Cache-Control: no-cache` + ETag, and every asset URL carries a content hash
  (`app.js?v=…`), so CDN or browser caching can't mix old and new files after a deploy.
- Responses carry a strict CSP (`script-src 'self' 'wasm-unsafe-eval'`); keep it if you add a proxy.
- The SQLite file is the only state — back it up.

Example container: `python:3.13-alpine`, read-only root filesystem, non-root user, `app/` and `site/` mounted read-only,
a writable volume for `DB_PATH`, health check on `/healthz`.
