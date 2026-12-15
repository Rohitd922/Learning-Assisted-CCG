"""Read live Windows campaign status without blocking atomic file replacement."""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path


def shared_read(path):
    """FILE_SHARE_DELETE is required while another process replaces status files."""
    path = Path(path).resolve()
    if os.name != "nt":
        return path.read_text(encoding="utf-8-sig")
    import msvcrt
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                               ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    api.CreateFileW.restype = wintypes.HANDLE
    handle = api.CreateFileW(str(path), 0x80000000, 1 | 2 | 4, None, 3, 0x80, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    with os.fdopen(descriptor, "rb") as stream:
        return stream.read().decode("utf-8-sig")


def read(path):
    return json.loads(shared_read(path))


def status(run):
    run = Path(run)
    progress = read(run / "progress.json")
    records = [read(path) for path in sorted((run / "records").glob("*.json"))]
    times = [r.get("total_online_seconds") for r in records]
    known = [v for v in times if isinstance(v, (int, float))]
    result = dict(run_directory=str(run), progress=progress,
                  terminal_capsules=len(records),
                  execution_counts=dict(Counter(r["execution_status"] for r in records)),
                  algorithm_counts=dict(Counter(r.get("algorithm_status") or "unavailable" for r in records)),
                  measured_online_seconds_sum=sum(known),
                  attempts_with_unknown_online_time=len(times)-len(known))
    worker = run / "active_worker.json"
    if worker.exists():
        result["last_worker_heartbeat"] = read(worker)
    if (run / "latest_calibration_report.json").exists():
        result["calibration"] = read(run / "latest_calibration_report.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(status(args.run), allow_nan=False))
