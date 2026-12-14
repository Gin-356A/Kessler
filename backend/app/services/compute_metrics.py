"""Lightweight host counters. No child processes or CUDA context on status reads."""
import ctypes as ct
import os
import sys
import threading
import time
from pathlib import Path

MIB = 1 << 20
_lock = threading.Lock()
_previous = None
_snapshot = {}
_nvml = None


def memory():
    try:
        if sys.platform == "win32":
            # MEMORYSTATUSEX consists of two DWORDs followed by seven DWORDLONGs.
            buf = (ct.c_uint64 * 8)()
            buf[0] = ct.sizeof(buf)
            if ct.windll.kernel32.GlobalMemoryStatusEx(buf):
                return buf[1] // MIB, buf[2] // MIB
        elif sys.platform.startswith("linux"):
            rows = {row.split(":")[0]: int(row.split()[1]) // 1024
                    for row in Path("/proc/meminfo").read_text().splitlines()}
            return rows["MemTotal"], rows["MemAvailable"]
    except (OSError, KeyError, ValueError, AttributeError):
        pass
    return None, None


def _ticks():
    try:
        if sys.platform == "win32":
            idle, kernel, user = (ct.c_uint64() for _ in range(3))
            if ct.windll.kernel32.GetSystemTimes(ct.byref(idle), ct.byref(kernel), ct.byref(user)):
                return kernel.value + user.value, idle.value
        elif sys.platform.startswith("linux"):
            with open("/proc/stat") as stream:
                fields = list(map(int, stream.readline().split()[1:9]))
            return sum(fields), fields[3] + fields[4]
    except (OSError, ValueError, AttributeError, IndexError):
        pass
    return None


def cpu():
    global _previous, _snapshot
    with _lock:
        now = time.monotonic()
        if _previous and now - _previous[0] < 1:
            return _snapshot
        ticks, process = _ticks(), time.process_time()
        host = own = None
        if _previous:
            start, old, used = _previous
            own = round(100 * (process - used) / ((now - start) * (os.cpu_count() or 1)), 2)
            if ticks and old and ticks[0] > old[0]:
                host = round(100 * (1 - (ticks[1] - old[1]) / (ticks[0] - old[0])), 2)
        _previous = now, ticks, process
        total, free = memory()
        _snapshot = dict(host_cpu=host, process_cpu=own, ram_mib=total, free_ram_mib=free)
        return _snapshot


class _Memory(ct.Structure):
    _fields_ = [(name, ct.c_ulonglong) for name in ("total", "free", "used")]


def device(bus):
    """Query the same physical GPU selected by CUDA, including remapped ordinals."""
    global _nvml
    if bus is None:
        return {}
    try:
        if _nvml is None:
            lib = ct.CDLL("nvml.dll" if sys.platform == "win32" else "libnvidia-ml.so.1")
            if lib.nvmlInit_v2():
                return {}
            _nvml = lib
        handle = ct.c_void_p()
        if isinstance(bus, int):
            rc = _nvml.nvmlDeviceGetHandleByIndex_v2(bus, ct.byref(handle))
        else:
            rc = _nvml.nvmlDeviceGetHandleByPciBusId_v2(bus.encode("ascii"), ct.byref(handle))
        if rc:
            return {}
        data = {}
        name = ct.create_string_buffer(128)
        if not _nvml.nvmlDeviceGetName(handle, name, len(name)):
            data["name"] = name.value.decode(errors="replace")
        mem, util, temp = _Memory(), (ct.c_uint * 2)(), ct.c_uint()
        if not _nvml.nvmlDeviceGetMemoryInfo(handle, ct.byref(mem)):
            data.update(free_vram_mib=mem.free // MIB, used_vram_mib=mem.used // MIB,
                        total_vram_mib=mem.total // MIB)
        if not _nvml.nvmlDeviceGetUtilizationRates(handle, util):
            data["device_gpu"] = util[0]
        if not _nvml.nvmlDeviceGetTemperature(handle, 0, ct.byref(temp)):
            data["temperature_c"] = temp.value
        return data
    except (OSError, AttributeError, ValueError):
        return {}
