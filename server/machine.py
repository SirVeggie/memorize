"""What depends on the operating system: making worker processes die with Memorize, stopping them, process trees,
and per-process GPU and RAM use. Windows: a job object and the GPU performance counters. Linux: process groups with a
parent-death signal, and NVML."""
from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Callable


def log(msg: str) -> None:
    print(f"[memorize] {time.strftime('%H:%M:%S')} {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Windows job object: workers die with the server, even if it crashes.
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
            log("could not create a job object; workers may outlive a crashed server")

    def add(self, proc: subprocess.Popen) -> None:
        if self.handle is not None:
            self._k32.AssignProcessToJobObject(self.handle, int(proc._handle))  # type: ignore[attr-defined]


JOB = KillOnCloseJob()


PRIORITIES = {"normal": (0, 0x20), "low": (10, 0x4000), "idle": (19, 0x40)}  # Linux nice, Windows priority class
OOM_SCORE_ADJ = 300  # when RAM runs out, the kernel kills a worker (reloaded on the next request) before the desktop


def _child_setup(nice: int) -> Callable[[], None]:
    def setup() -> None:  # runs in the child before exec (Linux)
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
        with contextlib.suppress(OSError):
            with open("/proc/self/oom_score_adj", "w") as f:
                f.write(str(OOM_SCORE_ADJ))
        if nice > os.getpriority(os.PRIO_PROCESS, 0):  # absolute (Memorize itself may run raised); before exec, so
            os.setpriority(os.PRIO_PROCESS, 0, nice)    # every thread the worker starts has it
    return setup


_scopes: bool | None = None


def scopes_available() -> bool:
    """Linux with a systemd user session: workers can run in their own scope, with a memory cap. Their own scope also
    means systemd-oomd, under memory pressure, kills that one worker rather than whatever runs Memorize."""
    global _scopes
    if _scopes is None:
        _scopes = False
        if sys.platform != "win32" and shutil.which("systemd-run"):
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                _scopes = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "--collect", "true"],
                                         capture_output=True, timeout=10).returncode == 0
        if not _scopes and sys.platform != "win32":
            log("no systemd user session: workers run without a memory cap")
    return _scopes


def spawn(cmd: list[str], cwd: Any, env: dict[str, str], priority: str = "normal", ram_max: int = 0,
          unit: str = "", **popen: Any) -> subprocess.Popen:
    """Start a worker that dies with Memorize, even if Memorize crashes. On Linux it leads its own process group, so
    stop() reaches its children too; the death signal covers the worker itself (its children go with stop()).
    priority: normal, low or idle CPU priority. ram_max (bytes, Linux with systemd only): the worker runs in its own
    scope (memorize-<unit>: give it something unique, like name and port), where the kernel stops it once it's past
    that and has a quarter of it in swap as well, instead of the whole system swapping. (Swap here is often zram,
    which is RAM too; without the swap limit a runaway worker just moves into it.)"""
    nice, win_class = PRIORITIES.get(priority, PRIORITIES["normal"])
    if sys.platform == "win32":
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, creationflags=win_class, **popen)
        JOB.add(proc)
        return proc
    if ram_max and scopes_available():  # systemd-run --scope execs the command itself: same pid, same group
        name = re.sub(r"[^\w.-]", "-", unit or os.path.basename(cmd[0]))
        cmd = ["systemd-run", "--user", "--scope", "--quiet", "--collect", f"--unit=memorize-{name}",
               "-p", f"MemoryMax={ram_max}", "-p", f"MemorySwapMax={ram_max // 4}", "--", *cmd]
    return subprocess.Popen(cmd, cwd=cwd, env=env, start_new_session=True, preexec_fn=_child_setup(nice), **popen)


def stop(proc: subprocess.Popen, force: bool = False) -> None:
    """Ask a worker to exit (force: kill it), with its children on Linux."""
    if sys.platform == "win32":
        (proc.kill if force else proc.terminate)()
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)


class GpuWarmer:
    """The gpu_warmer.py process: keeps the GPU's clocks up while running. ensure() starts it (blocking, ~0.3 s: run
    it in a thread); set() only writes to its stdin, so a pause reaches it in well under a millisecond."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.running = False
        self.unavailable: str | None = None  # why it can't run (no NVIDIA driver, say)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ensure(self) -> bool:
        if self.unavailable:
            return False
        if self.alive():
            return True
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_warmer.py")
        self.proc = spawn([sys.executable, script], os.path.dirname(script), dict(os.environ),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        first = self.proc.stdout.readline().strip() if self.proc.stdout else ""  # "ready" once CUDA is set up (~0.3 s)
        if first != "ready":
            self.unavailable = first or f"exited with code {self.proc.wait()}"
            log(f"GPU warmer unavailable: {self.unavailable}")
            self.proc = None
            return False
        self.running = False
        return True

    def set(self, run: bool) -> None:
        """Run or pause; running needs ensure() first (else nothing happens)."""
        if run == self.running or not self.alive():
            return
        try:
            self.proc.stdin.write("run\n" if run else "pause\n")
            self.running = run
        except (OSError, ValueError):  # it died; the next run() starts a new one
            self.proc, self.running = None, False

    def stop(self) -> None:
        if self.proc is not None:
            with contextlib.suppress(OSError, ValueError):
                self.proc.stdin.close()
            stop(self.proc, force=True)
            self.proc, self.running = None, False


try:
    import psutil
except ImportError:  # the web UI then shows no RAM figures
    psutil = None

try:
    import pynvml
except ImportError:  # nvidia-smi then gives the card's figures, and Linux has no per-process GPU use
    pynvml = None


class GpuMemory:
    """GPU memory per process and in total, and the card's name, size and load. Windows: memory from the performance
    counters (what Task Manager shows; NVML can't see per-process use under WDDM). Linux: all of it from NVML. The card's
    figures come from NVML, else nvidia-smi."""

    def __init__(self) -> None:
        self.pdh = None
        self.nvml = None
        self.info: dict[str, Any] = {}
        self.cached: tuple[float, dict[str, Any]] = (0.0, {})
        if sys.platform == "win32":
            import ctypes
            with contextlib.suppress(OSError):
                self.pdh = ctypes.WinDLL("pdh")
        if pynvml is not None:
            try:
                pynvml.nvmlInit()
                self.nvml = pynvml.nvmlDeviceGetHandleByIndex(0)
            except pynvml.NVMLError as e:
                log(f"NVML unavailable ({e}); using nvidia-smi")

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
        if self.nvml is not None:
            with contextlib.suppress(pynvml.NVMLError):
                return self._read_nvml(out)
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

    def _read_nvml(self, out: dict[str, Any]) -> dict[str, Any]:
        h = self.nvml
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        name = pynvml.nvmlDeviceGetName(h)
        out.update(name=name.decode() if isinstance(name, bytes) else name, total=mem.total,
                   util=float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu),
                   temp=float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)),
                   power=pynvml.nvmlDeviceGetPowerUsage(h) / 1000)
        if self.pdh is None:  # Linux: NVML sees each process (on Windows it reports None per process)
            out["used"] = mem.used
            for get in (pynvml.nvmlDeviceGetComputeRunningProcesses, pynvml.nvmlDeviceGetGraphicsRunningProcesses):
                for p in get(h):
                    if p.usedGpuMemory:
                        out["per_pid"][p.pid] = max(out["per_pid"].get(p.pid, 0), p.usedGpuMemory)
        elif out["used"] is None:
            out["used"] = mem.used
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
            # Private memory: the working set (RSS) also counts memory-mapped model files, which the OS can drop any
            # time. Windows reports it; on Linux, RSS minus shared (file-backed) pages comes close.
            total += info.private if hasattr(info, "private") else info.rss - getattr(info, "shared", 0)
    return total
