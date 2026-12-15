"""Persisted QPC online clocks, representational duration checks and honest charges."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import os
from pathlib import Path
import time

try:
    from .owned_process import WindowsOwnership,atomic,immutable,now,CLOCK_ID
except ImportError:
    from owned_process import WindowsOwnership,atomic,immutable,now,CLOCK_ID

NANOSECONDS=1_000_000_000
_QPC_API=None


def qpc_raw():
    """Raw ticks/frequency for the identical native Julia clock conversion."""
    global _QPC_API
    if os.name!="nt":raise RuntimeError("The declared native clock is Windows QPC")
    if _QPC_API is None:
        api=ctypes.WinDLL("kernel32",use_last_error=True)
        for name in ("QueryPerformanceCounter","QueryPerformanceFrequency"):
            fn=getattr(api,name);fn.argtypes=[ctypes.POINTER(ctypes.c_longlong)];fn.restype=wintypes.BOOL
        frequency=ctypes.c_longlong()
        if not api.QueryPerformanceFrequency(ctypes.byref(frequency)) or frequency.value<=0:
            raise ctypes.WinError(ctypes.get_last_error())
        _QPC_API=api,int(frequency.value)
    api,frequency=_QPC_API;ticks=ctypes.c_longlong()
    if not api.QueryPerformanceCounter(ctypes.byref(ticks)):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(ticks.value),frequency


def qpc_ns():
    ticks,frequency=qpc_raw()
    return ticks*NANOSECONDS//frequency


def qpc_snapshot():
    before=time.perf_counter_ns();ticks,frequency=qpc_raw();after=time.perf_counter_ns()
    raw_ns=ticks*NANOSECONDS//frequency
    return dict(clock_id=CLOCK_ID,perf_counter_before_ns=before,raw_qpc_ticks=ticks,
                qpc_frequency=frequency,raw_qpc_ns=raw_ns,perf_counter_after_ns=after,
                shared_epoch_verified=before-1<=raw_ns<=after+1,
                conversion="integer ticks*1000000000//frequency; no Float64 tick multiplication")


def duration_evidence(configured_seconds,effective_span_seconds,*,started_seconds=None,
                      deadline_seconds=None,started_ns=None,deadline_ns=None,
                      declared_configured_seconds=None):
    """Check a duration diagnostic without moving the actual compute deadline.

    Configured seconds must match exactly. A persisted integer deadline must
    differ by exactly configured nanoseconds. Float subtraction may round at
    the absolute clock magnitude; it is *only* a diagnostic check. Legacy
    capsules with no absolute anchors get a declared one-nanosecond metadata
    allowance, sufficient for the observed 2.91e-11s false positive.
    """
    finite=lambda value:isinstance(value,(float,int)) and not isinstance(value,bool) and math.isfinite(value)
    if not finite(configured_seconds) or configured_seconds<=0:
        raise ValueError("Invalid configured duration")
    if declared_configured_seconds is not None and declared_configured_seconds!=configured_seconds:
        raise ValueError("Configured online duration differs from the frozen protocol")
    if not finite(effective_span_seconds) or effective_span_seconds<=0:
        raise ValueError("Invalid effective duration diagnostic")
    expected_ns=round(configured_seconds*NANOSECONDS)
    if (started_ns is None)!=(deadline_ns is None):raise ValueError("Incomplete integer clock anchor")
    if started_ns is not None:
        if (not isinstance(started_ns,int) or not isinstance(deadline_ns,int)
                or isinstance(started_ns,bool) or isinstance(deadline_ns,bool)
                or deadline_ns-started_ns!=expected_ns):
            raise ValueError("Integer deadline differs from configured online allowance")
        if started_seconds is None:started_seconds=started_ns/NANOSECONDS
        if deadline_seconds is None:deadline_seconds=deadline_ns/NANOSECONDS
    if (started_seconds is None)!=(deadline_seconds is None):raise ValueError("Incomplete float clock anchor")
    if started_seconds is not None:
        if not finite(started_seconds) or not finite(deadline_seconds):raise ValueError("Nonfinite clock anchor")
        allowance=math.ulp(started_seconds)+math.ulp(deadline_seconds)+math.ulp(configured_seconds)
        provenance="Bounded Float64 subtraction/conversion at recorded absolute clock magnitudes"
    else:
        allowance=1/NANOSECONDS
        provenance="Legacy duration-diagnostic-only one-nanosecond allowance; configured duration still exact"
    difference=effective_span_seconds-configured_seconds
    if abs(difference)>allowance:
        raise ValueError("Effective deadline span differs beyond floating representation allowance")
    return dict(configured_seconds=configured_seconds,raw_effective_span_seconds=effective_span_seconds,
                difference_seconds=difference,metadata_rounding_allowance_seconds=allowance,
                validation_provenance=provenance,compute_deadline_changed=False,
                integer_deadline_verified=started_ns is not None)


class OnlineClock:
    """Create before instance input/setup; include marker persistence in charge."""
    def __init__(self,path,configured_seconds=600.,*,started_ns=None,clock=time.perf_counter_ns,
                 pid=None,creation_filetime=None):
        if not math.isfinite(configured_seconds) or configured_seconds<=0:
            raise ValueError("Invalid fixed online allowance")
        self.path=Path(path);self.clock=clock
        self.started_ns=clock() if started_ns is None else int(started_ns)
        self.configured_seconds=configured_seconds
        self.deadline_ns=self.started_ns+round(configured_seconds*NANOSECONDS)
        pid=os.getpid() if pid is None else int(pid)
        if creation_filetime is None:
            api=WindowsOwnership();handle=api.open(pid)
            if not handle:raise RuntimeError("Cannot establish online clock owner")
            try:creation_filetime=api.times(handle)["creation_filetime"]
            finally:api.close(handle)
        self.record=dict(schema_version="cnas_persisted_online_clock_v3",clock_id=CLOCK_ID,
            configured_seconds=configured_seconds,started_ns=self.started_ns,deadline_ns=self.deadline_ns,
            pid=pid,creation_filetime_string=str(creation_filetime),started_utc=now(),
            boundary="Before per-instance input/setup; marker write is included in online time",
            finished_ns=None,online_seconds=None)
        immutable(self.path,self.record)

    def remaining(self):return max(0.,(self.deadline_ns-self.clock())/NANOSECONDS)
    def elapsed(self):return (self.clock()-self.started_ns)/NANOSECONDS
    def finish(self):
        finished=self.clock();record=dict(self.record,finished_ns=finished,
            online_seconds=(finished-self.started_ns)/NANOSECONDS,
            deadline_overrun_seconds=max(0.,(finished-self.deadline_ns)/NANOSECONDS),finished_utc=now())
        immutable(self.path.with_name(self.path.name+".complete.json"),record)
        return record


def recover_attempt_charge(marker,process):
    """Return exact successful duration or declared interrupted observer charge.

    Observer charge is a measured *different boundary*, never a fabricated
    exclusive native duration. Its upper endpoint includes process cleanup and
    observer scheduling delay, all paid operational work after online start.
    """
    if marker.get("clock_id")!=CLOCK_ID:raise ValueError("Clock epochs are not proven compatible")
    start=marker.get("started_ns")
    if not isinstance(start,int):raise ValueError("Persisted integer online start missing")
    finish=marker.get("finished_ns")
    if finish is not None:
        if not isinstance(finish,int) or finish<start:raise ValueError("Invalid native completion clock")
        value=(finish-start)/NANOSECONDS
        return dict(charge_seconds=value,charge_boundary="native_completed_online_clock",
                    native_exclusive_online_seconds=value,native_exclusive_interval_seconds=[value,value])
    observed=process.get("exit_observed_ns")
    if process.get("observation_clock")!=CLOCK_ID:
        raise ValueError("Owned observer clock epoch is not proven compatible")
    if not isinstance(observed,int) or observed<start:
        return dict(charge_seconds=None,charge_boundary="unavailable",native_exclusive_online_seconds=None,
                    native_exclusive_interval_seconds=None)
    last_alive=process.get("last_alive_observed_ns")
    low=max(0.,(last_alive-start)/NANOSECONDS) if isinstance(last_alive,int) else 0.
    upper=(observed-start)/NANOSECONDS
    return dict(charge_seconds=upper,charge_boundary="observer_terminated_online_charge",
                native_exclusive_online_seconds=None,native_exclusive_interval_seconds=[0.,upper],
                native_process_online_interval_seconds=[min(low,upper),upper],
                interval_scope="Process exit is bracketed by last-alive/exit-observed samples; algorithm-only end is merely bounded between zero and observed span",
                observer_exit_ns=observed,online_started_ns=start,
                scientific_status_inferred=False)
