#!/usr/bin/env python3
"""Write site/kernel.wasm: two FLOP-throughput kernels, hand-encoded (no wabt needed).

  simd(iters: i32) -> f32    8 independent f32x4 chains, a = a*m + k   -> 64 FLOP per iteration
  scalar(iters: i32) -> f32  8 independent f32 chains,   a = a*m + k   -> 16 FLOP per iteration

Equivalent WAT (simd):
  (func (param $n i32) (result f32) (local v128 x10)
    ;; chains c1..c8 = splat(1 + i/100), m = splat(0.9999), k = splat(0.0001)
    (loop $l  c_i = f32x4.add(f32x4.mul(c_i, m), k) ...  (br_if $l (local.tee $n (i32.sub $n 1))))
    (f32x4.extract_lane 0 (c1 + c2 + ... + c8)))
"""
import pathlib, struct

def uleb(n):
    out = bytearray()
    while True:
        b = n & 0x7F; n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n: return bytes(out)

def vec(items): return uleb(len(items)) + b"".join(items)
def section(sid, body): return bytes([sid]) + uleb(len(body)) + body
def name(s): return uleb(len(s)) + s.encode()

I32, F32, V128 = 0x7F, 0x7D, 0x7B
LGET, LSET, LTEE = 0x20, 0x21, 0x22
def f32c(x): return b"\x43" + struct.pack("<f", x)
def simd(op, *imm): return b"\xfd" + uleb(op) + bytes(imm)
SPLAT, EXTRACT, ADD4, MUL4 = 0x13, 0x1F, 0xE4, 0xE6
F32ADD, F32MUL = 0x92, 0x94
CHAINS = 8

def loop_tail():  # n = n - 1; br_if 0 (n != 0); end loop
    return bytes([LGET, 0, 0x41, 1, 0x6B, LTEE, 0, 0x0D, 0, 0x0B])

def simd_body():
    c = bytearray()
    for i in range(CHAINS): c += f32c(1 + (i + 1) / 100) + simd(SPLAT) + bytes([LSET, 1 + i])
    c += f32c(0.9999) + simd(SPLAT) + bytes([LSET, 9])
    c += f32c(0.0001) + simd(SPLAT) + bytes([LSET, 10])
    c += b"\x03\x40"                                     # loop (empty block type)
    for i in range(CHAINS):
        c += bytes([LGET, 1 + i, LGET, 9]) + simd(MUL4) + bytes([LGET, 10]) + simd(ADD4) + bytes([LSET, 1 + i])
    c += loop_tail()
    c += bytes([LGET, 1])
    for i in range(1, CHAINS): c += bytes([LGET, 1 + i]) + simd(ADD4)
    c += simd(EXTRACT, 0) + b"\x0b"
    return vec([uleb(10) + bytes([V128])]) + bytes(c)

def scalar_body():
    c = bytearray()
    for i in range(CHAINS): c += f32c(1 + (i + 1) / 100) + bytes([LSET, 1 + i])
    c += b"\x03\x40"
    for i in range(CHAINS):
        c += bytes([LGET, 1 + i]) + f32c(0.9999) + bytes([F32MUL]) + f32c(0.0001) + bytes([F32ADD, LSET, 1 + i])
    c += loop_tail()
    c += bytes([LGET, 1])
    for i in range(1, CHAINS): c += bytes([LGET, 1 + i, F32ADD])
    c += b"\x0b"
    return vec([uleb(CHAINS) + bytes([F32])]) + bytes(c)

def code(body): return uleb(len(body)) + body

module = (b"\0asm" + struct.pack("<I", 1)
    + section(1, vec([b"\x60" + vec([bytes([I32])]) + vec([bytes([F32])])]))          # type 0: (i32) -> f32
    + section(3, vec([uleb(0), uleb(0)]))                                               # 2 functions of type 0
    + section(7, vec([name("simd") + b"\x00" + uleb(0), name("scalar") + b"\x00" + uleb(1)]))
    + section(10, vec([code(simd_body()), code(scalar_body())])))

out = pathlib.Path(__file__).parent / "site" / "kernel.wasm"
out.parent.mkdir(exist_ok=True)
out.write_bytes(module)
print(f"wrote {out} ({len(module)} bytes)")
