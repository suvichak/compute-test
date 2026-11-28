// GPU benchmarks: WebGPU (compute) and WebGL2 (fragment shaders). Main thread, offscreen targets.
const now = () => performance.now();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------- WebGPU ----------

const FMA_WGSL = /* wgsl */ `
struct P { iters: u32, seed: f32, m: f32, k: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> outv: array<vec4f>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  var a0 = vec4f(f32(gid.x) * 1e-7 + p.seed);
  var a1 = a0 + 0.01; var a2 = a0 + 0.02; var a3 = a0 + 0.03;
  var a4 = a0 + 0.04; var a5 = a0 + 0.05; var a6 = a0 + 0.06; var a7 = a0 + 0.07;
  let m = vec4f(p.m); let k = vec4f(p.k);
  for (var i = 0u; i < p.iters; i++) {
    a0 = fma(a0, m, k); a1 = fma(a1, m, k); a2 = fma(a2, m, k); a3 = fma(a3, m, k);
    a4 = fma(a4, m, k); a5 = fma(a5, m, k); a6 = fma(a6, m, k); a7 = fma(a7, m, k);
  }
  let s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  if (s.x == p.seed) { outv[gid.x % 1024u] = s; }
}`;
const FMA_THREADS = 2048 * 256;

const MM_N = 1024;
const MM_WGSL = /* wgsl */ `
const N = ${MM_N}u;
const T = 16u;
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
var<workgroup> As: array<array<f32, 16>, 16>;
var<workgroup> Bs: array<array<f32, 16>, 16>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let row = g.y; let col = g.x;
  var acc = 0.0;
  for (var t = 0u; t < N; t += T) {
    As[l.y][l.x] = A[row * N + t + l.x];
    Bs[l.y][l.x] = B[(t + l.y) * N + col];
    workgroupBarrier();
    for (var k = 0u; k < T; k++) { acc = fma(As[l.y][k], Bs[k][l.x], acc); }
    workgroupBarrier();
  }
  C[row * N + col] = acc;
}`;

// Time `run(reps)` (which submits `reps` units of work and resolves when the GPU is done) until >= `ms`.
// Calibrates reps so a single submission takes ~30-80 ms (short enough to avoid iOS GPU watchdogs).
// Stays inside the `ms` budget on very slow (software) GPUs: the calibration run counts as measured work.
async function timeGpu(run, ms, maxReps = 256) {
  const tw = now(); await run(1); const warm = now() - tw; // warm-up (pipeline compile, clocks)
  if (warm > 2 * ms) return 1 / (warm / 1000);           // one rep blows the budget: report it rather than overrun
  const end = now() + ms;
  let reps = 1, dt = 0;
  for (;;) {
    const t = now(); await run(reps); dt = now() - t;
    if (dt >= 30 || reps >= maxReps || now() >= end) break;
    reps = Math.min(maxReps, reps * (dt < 4 ? 8 : 2));
  }
  let units = reps, elapsed = dt;
  while (now() < end) {
    const t = now(); await run(reps); elapsed += now() - t; units += reps;
  }
  return units / (elapsed / 1000); // units per second
}

export async function webgpuInfo() {
  if (!navigator.gpu) return { available: false, reason: 'navigator.gpu missing (Safari 26+ / macOS 26, iOS 26 has WebGPU)' };
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return { available: false, reason: 'no WebGPU adapter' };
  const info = adapter.info || {};
  return { available: true, adapter, name: [info.vendor, info.architecture, info.description].filter(Boolean).join(' ') };
}

export async function webgpuSuite(ms, log) {
  const gi = await webgpuInfo();
  if (!gi.available) return { error: gi.reason };
  const device = await gi.adapter.requestDevice();
  let lost = null;
  device.lost.then((i) => { lost = i.message || 'device lost'; });
  try {
    // --- FMA peak ---
    const uni = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const out = device.createBuffer({ size: 1024 * 16, usage: GPUBufferUsage.STORAGE });
    const fmaPipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: FMA_WGSL }), entryPoint: 'main' } });
    const fmaBind = device.createBindGroup({ layout: fmaPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uni } }, { binding: 1, resource: { buffer: out } }] });
    const ITERS = 256;
    device.queue.writeBuffer(uni, 0, new Uint32Array([ITERS]));
    device.queue.writeBuffer(uni, 4, new Float32Array([Math.random() * 1e-3 + 1, 0.9999, 0.0001]));
    const runFma = async (reps) => {
      const enc = device.createCommandEncoder();
      for (let r = 0; r < reps; r++) {
        const pass = enc.beginComputePass();
        pass.setPipeline(fmaPipe); pass.setBindGroup(0, fmaBind); pass.dispatchWorkgroups(FMA_THREADS / 256);
        pass.end();
      }
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      if (lost) throw new Error(lost);
    };
    log('WebGPU FMA…');
    const fmaRate = await timeGpu(runFma, ms);
    const fmaGflops = fmaRate * FMA_THREADS * ITERS * 64 / 1e9;

    // --- 1024x1024 matrix multiply (tiled) ---
    const n2 = MM_N * MM_N;
    const a = new Float32Array(n2), b = new Float32Array(n2);
    for (let i = 0; i < n2; i++) { a[i] = ((i * 7) % 13) / 13 - 0.5; b[i] = ((i * 11) % 17) / 17 - 0.5; }
    const mk = (data, usage) => { const buf = device.createBuffer({ size: n2 * 4, usage }); if (data) device.queue.writeBuffer(buf, 0, data); return buf; };
    const A = mk(a, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST), B = mk(b, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const C = mk(null, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const mmPipe = await device.createComputePipelineAsync({ layout: 'auto', compute: { module: device.createShaderModule({ code: MM_WGSL }), entryPoint: 'main' } });
    const mmBind = device.createBindGroup({ layout: mmPipe.getBindGroupLayout(0), entries: [A, B, C].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const runMm = async (reps) => {
      const enc = device.createCommandEncoder();
      for (let r = 0; r < reps; r++) {
        const pass = enc.beginComputePass();
        pass.setPipeline(mmPipe); pass.setBindGroup(0, mmBind); pass.dispatchWorkgroups(MM_N / 16, MM_N / 16);
        pass.end();
      }
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      if (lost) throw new Error(lost);
    };
    log('WebGPU matrix multiply…');
    const mmRate = await timeGpu(runMm, ms, 64);
    const mmGflops = mmRate * 2 * MM_N ** 3 / 1e9;

    // correctness spot check (a wrong result would mean the timing is meaningless)
    const rb = device.createBuffer({ size: n2 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = device.createCommandEncoder(); enc.copyBufferToBuffer(C, 0, rb, 0, n2 * 4); device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const c = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap();
    for (const [r, col] of [[0, 0], [517, 3], [1023, 1023]]) {
      let s = 0; for (let k = 0; k < MM_N; k++) s += a[r * MM_N + k] * b[k * MM_N + col];
      if (Math.abs(s - c[r * MM_N + col]) > 1e-2 * Math.max(1, Math.abs(s))) throw new Error('matrix multiply gave a wrong result');
    }
    return { fma: fmaGflops, matmul: mmGflops, name: gi.name };
  } finally {
    device.destroy();
  }
}

// ---------- WebGL2 ----------

const VS = `#version 300 es
void main() { vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;
const FS_ALU = `#version 300 es
precision highp float;
uniform int iters; uniform float seed; uniform float m; uniform float k;
out vec4 o;
void main() {
  vec4 a = vec4(gl_FragCoord.xyxy * 1e-5 + seed), b = a + 0.01, c = a + 0.02, d = a + 0.03;
  vec4 mv = vec4(m), kv = vec4(k);
  for (int i = 0; i < iters; i++) { a = a * mv + kv; b = b * mv + kv; c = c * mv + kv; d = d * mv + kv; }
  o = (a + b + c + d) * 0.25 - vec4(0.5);
}`;
const FS_FILL = `#version 300 es
precision mediump float;
uniform vec4 col; out vec4 o;
void main() { o = col; }`;

export function webglInfo() {
  const cv = document.createElement('canvas');
  const gl = cv.getContext('webgl2', { antialias: false, depth: false, stencil: false, powerPreference: 'high-performance' });
  if (!gl) return { available: false };
  const ext = gl.getExtension('WEBGL_debug_renderer_info');
  const name = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  return { available: true, name };
}

export async function webglSuite(ms, log) {
  const cv = document.createElement('canvas'); cv.width = cv.height = 1;
  const gl = cv.getContext('webgl2', { antialias: false, depth: false, stencil: false, preserveDrawingBuffer: false, powerPreference: 'high-performance' });
  if (!gl) return { error: 'WebGL2 not available' };
  try {
    const prog = (fs) => {
      const p = gl.createProgram();
      for (const [type, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, fs]]) {
        const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        gl.attachShader(p, s);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return p;
    };
    const target = (size) => {
      const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, size, size);
      const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
      gl.viewport(0, 0, size, size);
      return size * size;
    };
    const px = new Uint8Array(4);
    const finish = () => gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); // forces the GPU to complete
    gl.bindVertexArray(gl.createVertexArray());

    // ALU: 32 FLOP per pixel per iteration
    const alu = prog(FS_ALU); gl.useProgram(alu);
    const ITERS = 128;
    gl.uniform1i(gl.getUniformLocation(alu, 'iters'), ITERS);
    gl.uniform1f(gl.getUniformLocation(alu, 'seed'), 1 + Math.random() * 1e-3);
    gl.uniform1f(gl.getUniformLocation(alu, 'm'), 0.9999);
    gl.uniform1f(gl.getUniformLocation(alu, 'k'), 0.0001);
    let pixels = target(1024);
    const runAlu = async (reps) => { for (let r = 0; r < reps; r++) gl.drawArrays(gl.TRIANGLES, 0, 3); finish(); await sleep(0); };
    log('WebGL2 shader ALU…');
    const aluRate = await timeGpu(runAlu, ms, 64);
    const aluGflops = aluRate * pixels * ITERS * 32 / 1e9;

    // Fill rate with additive blending (blending stops tile GPUs from discarding hidden overdraw)
    const fill = prog(FS_FILL); gl.useProgram(fill);
    gl.uniform4f(gl.getUniformLocation(fill, 'col'), 0.001, 0.002, 0.003, 0.004);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE);
    pixels = target(2048);
    const runFill = async (reps) => { for (let r = 0; r < reps * 8; r++) gl.drawArrays(gl.TRIANGLES, 0, 3); finish(); await sleep(0); };
    log('WebGL2 fill rate…');
    const fillRate = await timeGpu(runFill, ms, 64);
    const fillGpix = fillRate * 8 * pixels / 1e9;
    if (gl.isContextLost()) throw new Error('WebGL context lost');
    return { alu: aluGflops, fill: fillGpix };
  } finally {
    gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}
