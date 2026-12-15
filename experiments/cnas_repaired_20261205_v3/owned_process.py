"""Retained Windows handles and kill-on-close ownership, without legacy defaults."""
from __future__ import annotations

import ctypes
from contextlib import contextmanager
from contextvars import ContextVar
from ctypes import wintypes
from datetime import datetime,timezone,timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

try:
    from .monitor_campaign import read as shared_json
except ImportError:  # Direct bootstrap execution.
    from monitor_campaign import read as shared_json

# Deliberately share the existing kernel lock with V2 and every V3 coordinator.
SOLVER_LOCK=Path(__file__).resolve().parent.parent/"cnas_calibrated_20261205_v2/sequential_solver.lock"
_SLOTS={}
_TELEMETRY_CONTEXT=ContextVar("cnas_telemetry_context",default=False)
_TELEMETRY_FAILURES=ContextVar("cnas_telemetry_failures",default=None)
CLOCK_ID="time.perf_counter_ns / Windows QueryPerformanceCounter"


def clock_ns():
    """Cross-process Windows QPC clock; never use GetTickCount64 for timing."""
    return time.perf_counter_ns()


def clock_seconds():
    return clock_ns()/1_000_000_000


class AtomicWriteError(OSError):
    """Typed persistence failure; complete temporary bytes remain recoverable."""
    def __init__(self,path,temporary,cause,*,payload_sha256=None,temporary_complete=False):
        super().__init__(getattr(cause,"errno",None),str(cause),str(path))
        self.path=str(path)
        self.temporary_path=str(temporary) if temporary is not None else None
        self.payload_sha256=payload_sha256
        self.temporary_complete=temporary_complete
        self.original_type=type(cause).__name__
        self.original_winerror=getattr(cause,"winerror",None)


def transient_file_error(error):
    return (isinstance(error,PermissionError) or getattr(error,"winerror",None) in {5,32,33}
            or getattr(error,"errno",None) in {13,16,26})


def _retry_file(operation,*,retry_seconds):
    until=clock_ns()+int(retry_seconds*1_000_000_000)
    delay=.01
    while True:
        try:
            return operation()
        except OSError as error:
            if not transient_file_error(error) or clock_ns()>=until:
                raise
            time.sleep(min(delay,max(0.,(until-clock_ns())/1_000_000_000)))
            delay=min(.1,delay*2)


def now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00","Z")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path,value,*,retry_seconds=None,durable=None,overwrite=True):
    """Publish complete bytes atomically; a transient reader never loses them.

    Scientific writes retry up to five seconds and fsync. Inside a heartbeat,
    retry is short, fsync is omitted, and the owned observer treats a *typed*
    persistence failure as telemetry degradation rather than killing a solver.
    Ownership errors and STOP exceptions are never classified as telemetry.
    """
    path=Path(path)
    telemetry_context=_TELEMETRY_CONTEXT.get()
    if retry_seconds is None:retry_seconds=.1 if telemetry_context else 5.
    if durable is None:durable=not telemetry_context
    if retry_seconds<0:raise ValueError("Negative persistence retry allowance")
    try:
        payload=(json.dumps(value,indent=2,allow_nan=False)+"\n").encode("utf-8")
    except (TypeError,ValueError) as error:
        if telemetry_context:raise AtomicWriteError(path,None,error) from error
        raise
    payload_sha=hashlib.sha256(payload).hexdigest()
    temporary=path.with_name(path.name+f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    complete=False
    try:
        path.parent.mkdir(parents=True,exist_ok=True)
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            if durable:os.fsync(stream.fileno())
        complete=True
        if overwrite:
            _retry_file(lambda:os.replace(temporary,path),retry_seconds=retry_seconds)
        else:
            # Windows rename refuses an existing destination. Final immutable
            # scientific capsules are never overwritten by a retry.
            _retry_file(lambda:os.rename(temporary,path),retry_seconds=retry_seconds)
    except FileExistsError:
        if not overwrite and path.read_bytes()==payload:
            temporary.unlink(missing_ok=True)
            return
        raise
    except OSError as error:
        raise AtomicWriteError(path,temporary,error,payload_sha256=payload_sha,
                               temporary_complete=complete) from error


def immutable(path,value,**kwargs):
    """Atomic create-once capsule, allowing an identical idempotent replay."""
    return atomic(path,value,overwrite=False,**kwargs)


def telemetry(path,value,*,retry_seconds=.1):
    try:
        atomic(path,value,retry_seconds=retry_seconds,durable=False)
        return True
    except AtomicWriteError as error:
        failures=_TELEMETRY_FAILURES.get()
        if failures is not None:failures.append(error)
        return False


def _record_telemetry_error(result,directory,error):
    result["heartbeat_persistence_errors"]+=1
    warning=dict(observed_ns=clock_ns(),type=type(error).__name__,
                 path=error.path,temporary_path=error.temporary_path,
                 temporary_complete=error.temporary_complete,
                 payload_sha256=error.payload_sha256,
                 winerror=error.original_winerror)
    warnings=result.setdefault("heartbeat_persistence_diagnostics",[])
    if len(warnings)<64:warnings.append(warning)
    try:
        with (Path(directory)/"telemetry_errors.jsonl").open("ab") as stream:
            stream.write((json.dumps(warning,allow_nan=False)+"\n").encode())
    except OSError:
        result["telemetry_diagnostic_append_failures"]=result.get("telemetry_diagnostic_append_failures",0)+1


class FileTime(ctypes.Structure):
    _fields_=[("low",wintypes.DWORD),("high",wintypes.DWORD)]


class BasicLimits(ctypes.Structure):
    _fields_=[("process_time",ctypes.c_int64),("job_time",ctypes.c_int64),("flags",wintypes.DWORD),
        ("min_ws",ctypes.c_size_t),("max_ws",ctypes.c_size_t),("active",wintypes.DWORD),
        ("affinity",ctypes.c_size_t),("priority",wintypes.DWORD),("scheduling",wintypes.DWORD)]


class IOCounters(ctypes.Structure):
    _fields_=[(name,ctypes.c_uint64) for name in
        ("read_ops","write_ops","other_ops","read_bytes","write_bytes","other_bytes")]


class ExtendedLimits(ctypes.Structure):
    _fields_=[("basic",BasicLimits),("io",IOCounters),("process_memory",ctypes.c_size_t),
        ("job_memory",ctypes.c_size_t),("peak_process",ctypes.c_size_t),("peak_job",ctypes.c_size_t)]


class WindowsOwnership:
    def __init__(self):
        if os.name!="nt":
            raise RuntimeError("This runner requires the declared Windows ownership implementation")
        self.k=ctypes.WinDLL("kernel32",use_last_error=True)
        declarations={
            "OpenProcess":([wintypes.DWORD,wintypes.BOOL,wintypes.DWORD],wintypes.HANDLE),
            "CloseHandle":([wintypes.HANDLE],wintypes.BOOL),
            "GetProcessTimes":([wintypes.HANDLE]+[ctypes.POINTER(FileTime)]*4,wintypes.BOOL),
            "GetExitCodeProcess":([wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)],wintypes.BOOL),
            "WaitForSingleObject":([wintypes.HANDLE,wintypes.DWORD],wintypes.DWORD),
            "CreateJobObjectW":([ctypes.c_void_p,wintypes.LPCWSTR],wintypes.HANDLE),
            "SetInformationJobObject":([wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD],wintypes.BOOL),
            "AssignProcessToJobObject":([wintypes.HANDLE,wintypes.HANDLE],wintypes.BOOL),
            "TerminateJobObject":([wintypes.HANDLE,wintypes.UINT],wintypes.BOOL),
        }
        for name,(arguments,result) in declarations.items():
            method=getattr(self.k,name);method.argtypes=arguments;method.restype=result

    def close(self,handle):
        if handle:
            self.k.CloseHandle(handle)

    def open(self,pid):
        handle=self.k.OpenProcess(0x1000|0x100000,False,int(pid))
        if not handle and ctypes.get_last_error()==5:
            raise PermissionError("Cannot establish existing process ownership")
        return handle

    def times(self,handle):
        values=[FileTime() for _ in range(4)]
        if not self.k.GetProcessTimes(handle,*(ctypes.byref(v) for v in values)):
            raise ctypes.WinError(ctypes.get_last_error())
        ticks=[(int(v.high)<<32)|int(v.low) for v in values]
        return dict(creation_filetime=ticks[0],exit_filetime=ticks[1] or None,
                    kernel_seconds=ticks[2]/1e7,user_seconds=ticks[3]/1e7)

    def alive(self,handle):
        return self.k.WaitForSingleObject(handle,0)==258

    def exit_code(self,handle):
        value=wintypes.DWORD()
        if not self.k.GetExitCodeProcess(handle,ctypes.byref(value)):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(value.value)

    def job(self,handle):
        job=self.k.CreateJobObjectW(None,None)
        if not job:
            raise ctypes.WinError(ctypes.get_last_error())
        limits=ExtendedLimits();limits.basic.flags=0x2000
        if not self.k.SetInformationJobObject(job,9,ctypes.byref(limits),ctypes.sizeof(limits)):
            self.close(job);raise ctypes.WinError(ctypes.get_last_error())
        if not self.k.AssignProcessToJobObject(job,handle):
            self.close(job);raise ctypes.WinError(ctypes.get_last_error())
        return job

    def matches_alive(self,pid,creation):
        handle=self.open(pid)
        if not handle:
            return False
        try:
            return self.alive(handle) and self.times(handle)["creation_filetime"]==int(creation)
        finally:
            self.close(handle)


def acquire_lock(path):
    path=Path(path)
    api=WindowsOwnership()
    if path.exists():
        old=shared_json(path)
        if api.matches_alive(old["pid"],old["creation_filetime"]):
            raise RuntimeError("Matching live coordinator already owns this run")
        stale=path.with_name(path.name+".stale."+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
        _retry_file(lambda:os.rename(path,stale),retry_seconds=5.)
    handle=api.open(os.getpid())
    try:
        value=dict(pid=os.getpid(),creation_filetime=api.times(handle)["creation_filetime"],started_utc=now())
    finally:
        api.close(handle)
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,indent=2)
    return value


class SolverLease:
    def __init__(self,owner,path):
        self.owner,self.path=owner,path
    def set_worker(self,pid,creation_filetime):
        self.owner["worker"]=dict(pid=int(pid),creation_filetime=int(creation_filetime))
        # The kernel lease and retained job are authoritative. Advisory JSON
        # must not kill an already owned numerical child on a sharing race.
        if not telemetry(self.path,self.owner):
            self.owner["metadata_write_failures"]=self.owner.get("metadata_write_failures",0)+1
    def clear_worker(self):
        self.owner["worker"]=None
        telemetry(self.path,self.owner)


@contextmanager
def solver_slot(label="owned_numerical_worker",*,lock_path=SOLVER_LOCK,wait_seconds=3600):
    """Global kernel byte-range mutex; crash releases it, PID reuse is checked.

    The permanent lock file is never deleted. Atomic .owner.json metadata is
    separate from the locked byte. Reentrant within one sequential coordinator.
    """
    if os.name!="nt":
        raise RuntimeError("Declared solver mutex requires Windows")
    import msvcrt
    path=Path(lock_path).resolve();key=str(path)
    if key in _SLOTS:
        yield _SLOTS[key]
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    metadata=path.with_name(path.name+".owner.json")
    stream=path.open("a+b")
    stream.seek(0,2)
    if stream.tell()==0:
        stream.write(b".");stream.flush()
    until=clock_seconds()+wait_seconds
    try:
        while True:
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:
                if clock_seconds()>=until:
                    raise TimeoutError("Global sequential solver slot is owned by another application")
                time.sleep(.1)
        api=WindowsOwnership()
        if metadata.exists():
            old=shared_json(metadata)
            worker=old.get("worker")
            # A killed coordinator's job should kill its worker. Wait for the
            # exact child to finish before releasing another application.
            if old.get("held") and worker:
                end=clock_seconds()+30
                while api.matches_alive(worker["pid"],worker["creation_filetime"]):
                    if clock_seconds()>=end:
                        raise RuntimeError("Previous exact owned solver worker remains alive; refusing overlap")
                    time.sleep(.1)
        handle=api.open(os.getpid())
        try:
            creation=api.times(handle)["creation_filetime"]
        finally:
            api.close(handle)
        owner=dict(held=True,pid=os.getpid(),creation_filetime=creation,label=label,started_utc=now(),worker=None)
        lease=SolverLease(owner,metadata)
        _SLOTS[key]=lease
        atomic(metadata,owner)
        try:
            yield lease
        finally:
            _SLOTS.pop(key,None)
            owner.update(held=False,worker=None,released_utc=now())
            try:
                telemetry(metadata,owner)
            finally:
                stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
    finally:
        stream.close()


def run_owned(command, *, cwd, directory, timeout_seconds, environment=None, heartbeat=None):
    with solver_slot("owned numerical worker") as lease:
        return _run_owned(command,cwd=cwd,directory=directory,timeout_seconds=timeout_seconds,
                          environment=environment,heartbeat=heartbeat,lease=lease)


def _run_owned(command, *, cwd, directory, timeout_seconds, environment=None, heartbeat=None,lease=None):
    """Own exact child BEFORE releasing the bootstrap into application code.

    If assignment fails, no application/model code has run. A bootstrap orphan
    that never receives its PID/creation-bound gate exits after 30 seconds.
    Ambient environment values may be inherited for execution; none is logged.
    """
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    command=list(map(str,command));cwd=Path(cwd).resolve()
    bootstrap=Path(__file__).with_name("owned_worker_entry.py")
    spec=directory/"owned_spec.json"
    gate=directory/"owned_release.json"
    immutable(spec,dict(command=command,cwd=str(cwd),gate_path=str(gate),bootstrap_sha256=sha(bootstrap),
                     parent_pid=os.getpid(),created_utc=now()))
    api=WindowsOwnership()
    before_ns=clock_ns()
    before=before_ns/1_000_000_000
    result=dict(command=command,cwd=str(cwd),started_utc=now(),timeout_seconds=timeout_seconds,
                bootstrap_sha256=sha(bootstrap),ownership_source_sha256=sha(__file__),
                log_path=str(directory/"process.log"),environment_persisted=False)
    result.update(observation_clock=CLOCK_ID,
                  process_observer_started_ns=before_ns,heartbeat_persistence_errors=0,
                  application_gate_released=False)
    job=None;process=None;handle=None
    try:
        with (directory/"process.log").open("xb") as log:
            process=subprocess.Popen([command[0],str(bootstrap),"--spec",str(spec)],cwd=cwd,env=environment,
                stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            # Popen retains this handle even if the short-lived child exits;
            # no PID lookup can accidentally observe a recycled process.
            handle=int(process._handle)
            identity=api.times(handle)["creation_filetime"]
            result.update(pid=process.pid,creation_filetime=identity)
            job=api.job(handle)
            if lease:
                lease.set_worker(process.pid,identity)
            result["job_kill_on_close"]=True
            immutable(directory/"owned_launch.json",result)
            immutable(gate,dict(pid=process.pid,creation_filetime=identity,spec_sha256=sha(spec),released_utc=now()))
            result.update(application_gate_released=True,application_gate_released_observed_ns=clock_ns())
            while True:
                # Sample BEFORE polling: if poll reports alive, this sample is
                # a sound lower bound on process exit. A sample after polling
                # could instead land just after a very short-lived child exits.
                polled_ns=clock_ns()
                if process.poll() is not None:
                    result["exit_observed_ns"]=clock_ns()
                    break
                result["last_alive_observed_ns"]=polled_ns
                observed_ns=clock_ns()
                if observed_ns-before_ns>int(timeout_seconds*1_000_000_000):
                    result["termination_requested_ns"]=clock_ns()
                    api.k.TerminateJobObject(job,124)
                    result["process_timeout"]=True
                    break
                if heartbeat:
                    token=_TELEMETRY_CONTEXT.set(True)
                    failures=[];failure_token=_TELEMETRY_FAILURES.set(failures)
                    try:
                        heartbeat(dict(pid=process.pid,creation_filetime=identity,
                                       elapsed_seconds=(clock_ns()-before_ns)/1_000_000_000,
                                       observer_clock_ns=clock_ns()))
                    except AtomicWriteError as error:
                        # Only a failed status-file publication is nonfatal.
                        # STOP BaseExceptions, ownership checks, programming
                        # errors and arbitrary PermissionErrors still abort.
                        failures.append(error)
                    finally:
                        for error in failures:_record_telemetry_error(result,directory,error)
                        _TELEMETRY_FAILURES.reset(failure_token)
                        _TELEMETRY_CONTEXT.reset(token)
                try:
                    process.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    pass
            process.wait(timeout=30)
            result["exit_observed_ns"]=clock_ns()
            result.update(exit_code=api.exit_code(handle),**api.times(handle))
    except BaseException as exc:
        result["ownership_or_observer_error"]=dict(type=type(exc).__name__,message=str(exc))
        if process is not None and process.poll() is None:
            result["termination_requested_ns"]=clock_ns()
            if job:
                api.k.TerminateJobObject(job,125)
            else:
                process.terminate()
            process.wait(timeout=30)
            result["exit_observed_ns"]=clock_ns()
        if handle:
            result.update(exit_code=api.exit_code(handle),**api.times(handle))
        raise
    finally:
        # Closing this owned job also closes any application subprocess tree.
        api.close(job)
        if lease:
            lease.clear_worker()
            result["lease_metadata_persistence_failures"]=lease.owner.get("metadata_write_failures",0)
        observed_end_ns=clock_ns()
        result.setdefault("exit_observed_ns",observed_end_ns if process is not None and process.poll() is not None else None)
        result.update(finished_utc=now(),process_observer_finished_ns=observed_end_ns,
                      process_wall_seconds=(observed_end_ns-before_ns)/1_000_000_000)
        if (directory/"process.log").exists():
            result["log_sha256"]=sha(directory/"process.log")
        immutable(directory/"owned_completion.json",result)
    return result
