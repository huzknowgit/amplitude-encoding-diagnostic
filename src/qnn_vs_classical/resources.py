"""Process resource measurement and environment capture (stdlib only).

Memory numbers are process-wide: ``current_rss_mb`` is the working set at call
time and ``peak_rss_mb`` is the lifetime peak of the whole process, which is
monotone non-decreasing across runs. Per-training-run peaks are not obtainable
without polling, so downstream analysis treats these as coarse resource
context, not per-model measurements.
"""

from __future__ import annotations

import platform
import sys
from typing import TypedDict


class MemoryInfo(TypedDict):
    current_rss_mb: float
    peak_rss_mb: float


def process_memory_mb() -> MemoryInfo:
    """Return current and lifetime-peak resident memory of this process in MiB.

    Uses the Win32 GetProcessMemoryInfo API on Windows and ``resource`` on
    POSIX. Returns zeros if neither backend is available.
    """

    if sys.platform == "win32":
        try:
            import ctypes
            import ctypes.wintypes as wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            # Explicit signatures: without them ctypes truncates the 64-bit
            # pseudo-handle from GetCurrentProcess to c_int and the call fails.
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(
                kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
            ):
                return {
                    "current_rss_mb": counters.WorkingSetSize / (1024**2),
                    "peak_rss_mb": counters.PeakWorkingSetSize / (1024**2),
                }
        except (OSError, AttributeError):
            pass
        return {"current_rss_mb": 0.0, "peak_rss_mb": 0.0}

    try:
        import resource

        peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # ru_maxrss is KiB on Linux, bytes on macOS.
        scale = 1024**2 if sys.platform == "darwin" else 1024
        peak_mb = peak_kb / scale
        return {"current_rss_mb": peak_mb, "peak_rss_mb": peak_mb}
    except (ImportError, OSError):
        return {"current_rss_mb": 0.0, "peak_rss_mb": 0.0}


def environment_info() -> dict[str, str]:
    """Capture the software/hardware context needed to reproduce a run."""

    import numpy
    import pandas
    import sklearn
    import torch

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit_learn": sklearn.__version__,
        "torch_num_threads": str(torch.get_num_threads()),
        "cuda_available": str(torch.cuda.is_available()),
    }
