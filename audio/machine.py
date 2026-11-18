"""What depends on the operating system: making worker processes die with the gateway, process trees,
and per-process GPU and RAM use. Windows today; a Linux port replaces this module's internals only."""
from __future__ import annotations

import asyncio
import contextlib
import re
import subprocess
import sys
import time
from typing import Any


def log(msg: str) -> None:
    print(f"[gateway] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Windows job object: workers die with the gateway, even if it crashes.
# --------------------------------------------------------------------------- #
class KillOnCloseJob:
    def __init__(self) -> None:
        self.handle = None
        if sys.platform != "win32":
            return
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

        class IoCounters(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", Basic), ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        handle = k32.CreateJobObjectW(None, None)
        if handle and k32.SetInformationJobObject(handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            self.handle = handle
            self._k32 = k32
        else:
            log("could not create a job object; workers may outlive a crashed gateway")

    def add(self, proc: subprocess.Popen) -> None:
        if self.handle is not None:
            self._k32.AssignProcessToJobObject(self.handle, int(proc._handle))  # type: ignore[attr-defined]


JOB = KillOnCloseJob()


try:
    import psutil
except ImportError:  # the web UI then shows no RAM figures
    psutil = None


class GpuMemory:
    """Dedicated GPU memory per process and in total, from Windows' performance counters (what Task Manager
    shows; nvidia-smi can't see per-process use under WDDM), plus the card's name, size and load from nvidia-smi."""

    def __init__(self) -> None:
        self.pdh = None
        self.info: dict[str, Any] = {}
        self.cached: tuple[float, dict[str, Any]] = (0.0, {})
        if sys.platform == "win32":
            import ctypes
            with contextlib.suppress(OSError):
                self.pdh = ctypes.WinDLL("pdh")

    def _counter(self, path: str) -> dict[str, int]:
        import ctypes
        from ctypes import wintypes

        class Value(ctypes.Structure):
            _fields_ = [("CStatus", wintypes.DWORD), ("largeValue", ctypes.c_longlong)]

        class Item(ctypes.Structure):
            _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", Value)]

        pdh, query, counter = self.pdh, wintypes.HANDLE(), wintypes.HANDLE()
        if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)) != 0:
            return {}
        try:
            if pdh.PdhAddEnglishCounterW(query, path, None, ctypes.byref(counter)) != 0:
                return {}
            pdh.PdhCollectQueryData(query)
            size, count = wintypes.DWORD(0), wintypes.DWORD(0)
            pdh.PdhGetFormattedCounterArrayW(counter, 0x400, ctypes.byref(size), ctypes.byref(count), None)
            buf = (ctypes.c_byte * size.value)()
            if pdh.PdhGetFormattedCounterArrayW(counter, 0x400, ctypes.byref(size), ctypes.byref(count), buf) != 0:
                return {}
            items = ctypes.cast(buf, ctypes.POINTER(Item))
            return {items[i].szName: items[i].FmtValue.largeValue for i in range(count.value)}
        finally:
            pdh.PdhCloseQuery(query)

    def _read(self) -> dict[str, Any]:
        out: dict[str, Any] = {"per_pid": {}, "used": None}
        if self.pdh is not None:
            for inst, value in self._counter(r"\GPU Process Memory(*)\Dedicated Usage").items():
                m = re.match(r"pid_(\d+)_", inst)
                if m:
                    out["per_pid"][int(m.group(1))] = out["per_pid"].get(int(m.group(1)), 0) + value
            adapters = self._counter(r"\GPU Adapter Memory(*)\Dedicated Usage")
            out["used"] = max(adapters.values()) if adapters else None
        with contextlib.suppress(Exception):
            line = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu,"
                                   "temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True, timeout=5).stdout.splitlines()[0]
            name, *values = [p.strip() for p in line.split(",")]

            def number(text: str) -> float | None:
                try:
                    return float(text)
                except ValueError:  # "[N/A]"
                    return None

            total, used, util, temp, power = (number(v) for v in values)
            out.update(name=name, total=int(total * 2**20) if total else None, util=util, temp=temp, power=power)
            if out["used"] is None and used is not None:
                out["used"] = int(used * 2**20)
        return out

    async def read(self, fresh: bool = False) -> dict[str, Any]:
        at, data = self.cached
        if fresh or time.monotonic() - at > 2:
            data = await asyncio.to_thread(self._read)
            self.cached = (time.monotonic(), data)
        return data


GPU = GpuMemory()


def process_tree(pid: int) -> list[int]:
    if psutil is None:
        return [pid]
    try:
        return [pid, *(c.pid for c in psutil.Process(pid).children(recursive=True))]
    except psutil.Error:
        return [pid]


def ram_of(pids: list[int]) -> int | None:
    if psutil is None:
        return None
    total = 0
    for pid in pids:
        with contextlib.suppress(psutil.Error):
            info = psutil.Process(pid).memory_info()
            # Private memory: the working set also counts memory-mapped model files, which the OS can drop any time.
            total += getattr(info, "private", info.rss)
    return total
