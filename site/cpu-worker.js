// CPU / memory / WebAssembly benchmark kernels. Runs in a Web Worker so the page stays responsive.
'use strict';

const now = () => performance.now();

// Run fn(n) with growing n until one call takes >= 40 ms, then keep calling until `ms` has passed.
// Returns work units per second (fn returns the units it did).
function measure(fn, ms) {
  let n = 1, t0, dt, units;
  for (;;) {
    t0 = now(); units = fn(n); dt = now() - t0;
    if (dt >= 40 || n >= 1 << 30) break;
    n *= dt < 4 ? 8 : 2;
  }
  let total = units, elapsed = dt;
  const end = t0 + ms;
  while (now() < end) {
    t0 = now(); total += fn(n); elapsed += now() - t0;
  }
  return total / (elapsed / 1000);
}

let sink = 0; // results go here so the JIT cannot drop the work

// 1) Integer: xorshift32 + mixing. Unit = one iteration.
// Fixed-count inner loop: a loop bound of `n * 100000` made V8 compile it either fast or ~2.6x slow at random.
function kInt(n) {
  let x = 0x12345678 | 0, acc = 0;
  for (let r = 0; r < n; r++) {
    for (let i = 0; i < 100000; i++) {
      x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
      acc = (acc + (x & 0xffff) * 31) | 0;
    }
  }
  sink ^= acc;
  return n * 100000;
}

// 2) Float: Mandelbrot on a 64x64 grid, 256 max iterations. Unit = one inner iteration.
function kFloat(n) {
  let iters = 0;
  for (let r = 0; r < n; r++) {
    for (let py = 0; py < 64; py++) {
      const ci = -1.2 + py * (2.4 / 64) + r * 1e-9;
      for (let px = 0; px < 64; px++) {
        const cr = -2.1 + px * (2.8 / 64);
        let zr = 0, zi = 0, k = 0;
        while (k < 256 && zr * zr + zi * zi < 4) {
          const t = zr * zr - zi * zi + cr;
          zi = 2 * zr * zi + ci; zr = t; k++;
        }
        iters += k;
      }
    }
  }
  sink ^= iters;
  return iters;
}

// 3) SHA-256 over a 64 KB buffer. Unit = byte.
const K256 = new Uint32Array([
  0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
  0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
  0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
  0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
  0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
  0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2]);
const shaBuf = new Uint8Array(65536).map((_, i) => (i * 131 + 7) & 255);
const W = new Uint32Array(64), HS = new Uint32Array(8);
function sha256(buf) { // blocks only (buffer is a multiple of 64 bytes); enough for a benchmark
  HS.set([0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19]);
  for (let off = 0; off < buf.length; off += 64) {
    for (let i = 0; i < 16; i++) {
      const j = off + i * 4;
      W[i] = (buf[j] << 24) | (buf[j + 1] << 16) | (buf[j + 2] << 8) | buf[j + 3];
    }
    for (let i = 16; i < 64; i++) {
      const a = W[i - 15], b = W[i - 2];
      const s0 = ((a >>> 7) | (a << 25)) ^ ((a >>> 18) | (a << 14)) ^ (a >>> 3);
      const s1 = ((b >>> 17) | (b << 15)) ^ ((b >>> 19) | (b << 13)) ^ (b >>> 10);
      W[i] = W[i - 16] + s0 + W[i - 7] + s1;
    }
    let a = HS[0], b = HS[1], c = HS[2], d = HS[3], e = HS[4], f = HS[5], g = HS[6], h = HS[7];
    for (let i = 0; i < 64; i++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const t1 = (h + S1 + ((e & f) ^ (~e & g)) + K256[i] + W[i]) | 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const t2 = (S0 + ((a & b) ^ (a & c) ^ (b & c))) | 0;
      h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
    }
    HS[0] += a; HS[1] += b; HS[2] += c; HS[3] += d; HS[4] += e; HS[5] += f; HS[6] += g; HS[7] += h;
  }
  return HS[0];
}
function kHash(n) {
  for (let i = 0; i < n; i++) sink ^= sha256(shaBuf);
  return n * shaBuf.length;
}

// 4) Sort 100k random doubles. Unit = element.
const SORT_N = 100000;
const sortSrc = new Float64Array(SORT_N), sortBuf = new Float64Array(SORT_N);
{ let s = 1; for (let i = 0; i < SORT_N; i++) { s = (s * 1103515245 + 12345) & 0x7fffffff; sortSrc[i] = s / 0x7fffffff; } }
function kSort(n) {
  for (let i = 0; i < n; i++) { sortBuf.set(sortSrc); sortBuf.sort(); sink += sortBuf[i % SORT_N]; }
  return n * SORT_N;
}

function cpuSuite(ms) {
  return {
    int: measure(kInt, ms) / 1e6,     // M iterations / s
    float: measure(kFloat, ms) / 1e6, // M Mandelbrot iterations / s
    hash: measure(kHash, ms) / 1e6,   // MB/s
    sort: measure(kSort, ms) / 1e6,   // M elements / s
  };
}

// Memory bandwidth: 32 MB Float64Arrays, repeated for `ms` (at least 3 rounds). Best round wins. GB/s.
function memSuite(ms) {
  const N = 4 * 1024 * 1024, bytes = N * 8;
  const a = new Float64Array(N), b = new Float64Array(N);
  for (let i = 0; i < N; i++) a[i] = i;
  let write = 0, read = 0, copy = 0;
  const end = now() + ms;
  for (let r = 0; r < 3 || now() < end; r++) {
    let t = now(); b.fill(r + 1); write = Math.max(write, bytes / ((now() - t) / 1000));
    t = now(); let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (let i = 0; i < N; i += 4) { s0 += a[i]; s1 += a[i + 1]; s2 += a[i + 2]; s3 += a[i + 3]; }
    read = Math.max(read, bytes / ((now() - t) / 1000)); sink += s0 + s1 + s2 + s3;
    t = now(); b.set(a); copy = Math.max(copy, 2 * bytes / ((now() - t) / 1000));
  }
  sink += b[123];
  return { write: write / 1e9, read: read / 1e9, copy: copy / 1e9 };
}

// WebAssembly: kernel.wasm exports simd(n) (64 FLOP/iter) and scalar(n) (16 FLOP/iter). GFLOPS.
async function wasmSuite(ms) {
  if (typeof WebAssembly !== 'object' || !WebAssembly.validate) return { error: 'WebAssembly not available' };
  const bytes = await (await fetch('kernel.wasm?v=__V__')).arrayBuffer();
  if (!WebAssembly.validate(bytes)) return { error: 'WebAssembly SIMD not supported' };
  const { instance } = await WebAssembly.instantiate(bytes);
  const { simd, scalar } = instance.exports;
  const g = (fn, flops) => measure(n => { sink += fn(n * 100000); return n * 100000 * flops; }, ms) / 1e9;
  return { simd: g(simd, 64), scalar: g(scalar, 16) };
}

self.onmessage = async (e) => {
  const { cmd, ms, startAt } = e.data;
  try {
    if (cmd === 'ready') { self.postMessage({ ok: true }); return; }
    if (startAt) while (Date.now() < startAt) { /* line up all workers */ }
    let result;
    if (cmd === 'cpu') result = cpuSuite(ms);
    else if (cmd === 'mem') result = memSuite(ms);
    else if (cmd === 'probe') result = measure(kInt, ms) / 1e6;
    else if (cmd === 'wasm') result = await wasmSuite(ms);
    self.postMessage({ ok: true, result, sink });
  } catch (err) {
    self.postMessage({ ok: false, error: String(err && err.message || err) });
  }
};
