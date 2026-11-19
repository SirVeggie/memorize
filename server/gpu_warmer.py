"""Keeps the GPU at its working clocks between requests (Memorize's keepWarm), as a separate process.

An idle GPU drops to low clocks within seconds, and the next request then runs slowly until the driver clocks it back
up: measured on a 3090, VoxCPM2's first audio came after ~330 ms instead of ~100 ms. Short pings don't help (the
driver only clocks up under sustained load), but a one-thread spin kernel run back to back does: it holds full clocks
while using one SM of the card. Running beside a real job it would slow that job (~16%: the GPU time-slices between
processes), so Memorize pauses it at the start of every GPU request; a pause takes at most one kernel (~1 ms).

Talks to Memorize on stdin: "run", "pause". Exits when stdin closes. Needs only the NVIDIA driver (CUDA driver API
through ctypes): no torch, ~100 MB of VRAM for its context.
"""
from __future__ import annotations

import ctypes
import sys
import threading

KERNEL_NS = 1_000_000  # each kernel spins this long: the most a pause has to wait

PTX = rb"""
.version 7.0
.target sm_52
.address_size 64
.visible .entry spin(.param .u64 ns)
{
  .reg .u64 %rd<5>;
  .reg .pred %p;
  ld.param.u64 %rd1, [ns];
  mov.u64 %rd2, %globaltimer;
LOOP:
  mov.u64 %rd3, %globaltimer;
  sub.u64 %rd4, %rd3, %rd2;
  setp.lt.u64 %p, %rd4, %rd1;
  @%p bra LOOP;
  ret;
}
"""


def main() -> None:
    cu = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")

    def check(code: int, what: str) -> None:
        if code != 0:
            raise RuntimeError(f"{what}: CUDA error {code}")

    check(cu.cuInit(0), "cuInit")
    dev, ctx, mod, fn = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_void_p()
    check(cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    check(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0x04, dev), "cuCtxCreate")  # blocking sync: waits sleep, not spin
    check(cu.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(PTX)), "cuModuleLoadData")
    check(cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"spin"), "cuModuleGetFunction")
    ns = ctypes.c_uint64(KERNEL_NS)
    params = (ctypes.c_void_p * 1)(ctypes.c_void_p(ctypes.addressof(ns)))
    running = threading.Event()

    def spin() -> None:
        cu.cuCtxSetCurrent(ctx)
        while True:
            running.wait()
            check(cu.cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, None, params, None), "cuLaunchKernel")
            check(cu.cuCtxSynchronize(), "cuCtxSynchronize")

    threading.Thread(target=spin, daemon=True).start()
    print("ready", flush=True)
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "run":
            running.set()
        elif cmd == "pause":
            running.clear()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # no NVIDIA GPU or driver: Memorize just runs without it
        print(f"unavailable: {e}", flush=True)
        sys.exit(1)
