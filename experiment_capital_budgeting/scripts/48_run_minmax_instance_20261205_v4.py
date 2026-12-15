"""One immutable MIN/MAX-CB attempt; the campaign coordinator owns gates.

Run only after the relevant correctness/calibration gate. An interrupted attempt
is preserved; an explicitly authorized operational retry needs a new output path.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiment_capital_budgeting/src"))
sys.path.insert(0, str(ROOT))


def utc():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    import numpy as np
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        native = value.item()
        if isinstance(native, np.generic):
            if np.issubdtype(value.dtype, np.floating) and not np.isfinite(value):
                return None
            raise TypeError("NumPy scalar has no lossless conversion to a JSON-native scalar: " + str(value.dtype))
        return clean(native)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [clean(v) for v in value]
    return value


def atomic(path, value):
    from experiments.cnas_repaired_20261205_v3.owned_process import atomic as durable_atomic
    return durable_atomic(path,clean(value))


def validate_protocol(protocol, stage, capacity, lower_target, active_sources):
    if protocol.get("stage") != stage:
        raise ValueError("Frozen protocol stage identity mismatch")
    if protocol.get("online_seconds") != 600:
        raise ValueError("Frozen protocol must explicitly declare online_seconds=600")
    if "outer_max_iterations" not in protocol or protocol["outer_max_iterations"] is not None:
        raise ValueError("Frozen protocol must explicitly declare outer_max_iterations=null")
    if protocol.get("correctness_gate_passed") is not True:
        raise ValueError("Correctness gate has not passed")
    if not re.fullmatch(r"[0-9a-fA-F]{64}",str(protocol.get("plan_sha256",""))):
        raise ValueError("Explicit immutable plan checksum required")
    frozen=protocol.get("source_sha256")
    if not isinstance(frozen,dict) or not frozen:
        raise ValueError("Explicit nonempty frozen source checksums required")
    normalized={relative.replace("\\","/"):expected for relative,expected in frozen.items()}
    if len(normalized)!=len(frozen) or not set(active_sources).issubset(normalized):
        raise ValueError("Frozen protocol does not cover every active CLI/controller/adapter dependency")
    if any(normalized[relative]!=actual for relative,actual in active_sources.items()):
        raise ValueError("Active source differs from frozen protocol")
    if (lower_target,capacity) not in {(4,8),(8,16),(16,32)}:
        raise ValueError("Unregistered MIN/MAX band")
    if protocol.get("band_candidates") != [[4,8],[8,16],[16,32]]:
        raise ValueError("Frozen MIN/MAX candidate bands differ")
    rule_name=protocol.get("minmax_rule_path")
    rule_sha=protocol.get("minmax_rule_sha256")
    if not isinstance(rule_name,str) or not re.fullmatch(r"[0-9a-f]{64}",str(rule_sha)):
        raise ValueError("Explicit scientific MIN/MAX rule binding required")
    rule_path=(ROOT/rule_name).resolve()
    if not rule_path.is_relative_to(ROOT) or checksum(rule_path)!=rule_sha:
        raise ValueError("Frozen scientific MIN/MAX rule differs")
    rule=json.loads(rule_path.read_text(encoding="utf-8-sig"))
    if rule.get("candidate_bands") != [[4,8],[8,16],[16,32]]:
        raise ValueError("Scientific MIN/MAX rule candidate bands differ")
    if stage=="primary":
        if protocol.get("application_calibration_passed") is not True:
            raise ValueError("Application MIN/MAX calibration has not passed")
        if protocol.get("selected_band") != [lower_target,capacity]:
            raise ValueError("CLI band differs from the frozen calibrated band")
    for relative,expected in normalized.items():
        path=(ROOT/relative).resolve()
        if not path.is_relative_to(ROOT) or checksum(path)!=expected:
            raise ValueError("Frozen protocol source mismatch: "+relative)


def main(argv=None, *, instance_loader=None, surrogate_loader=None, solver=None, clock=time.perf_counter):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--capacity", type=int, required=True, choices=(8,16,32))
    parser.add_argument("--lower-target", type=int, required=True, choices=(4,8,16))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale-record", type=Path)
    parser.add_argument("--runtime-path", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--plan", type=Path,help="Verify the coordinator's exact preregistered/frozen plan checksum")
    parser.add_argument("--stage", choices=("correctness","establishment","calibration","primary"), default="correctness")
    args = parser.parse_args(argv)
    if (args.lower_target,args.capacity) not in {(4,8),(8,16),(16,32)}:
        raise ValueError("Unregistered MIN/MAX lower-target/hard-ceiling pair")
    process_started, started_utc = clock(), utc()
    output = args.output.resolve()
    marker = output.with_name(output.name+".started.json")
    if output.exists() or marker.exists():
        raise FileExistsError("Immutable attempt exists; preserve it and use a separately declared retry output")
    if not output.is_relative_to(ROOT):
        raise ValueError("Attempt artifacts must remain within the workspace")
    if args.stage != "correctness" and args.protocol is None:
        raise ValueError("Campaign attempts require a frozen protocol from the gated coordinator")
    runtime = args.runtime_path.resolve() if args.runtime_path else None
    if runtime:
        sys.path.insert(0,str(runtime))
    from capital_budgeting.repaired_contract_20261205_v3 import CalibratedCapitalSettings
    settings = CalibratedCapitalSettings(args.capacity)
    source_paths = [Path(__file__), ROOT / "experiment_capital_budgeting/src/capital_budgeting/repaired_contract_20261205_v3.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/minmax_solver_20261205_v4.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/repaired_recourse_20261205_v3.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/v22_persistent_master_solver.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/problem.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/lp_ascent.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/ccg_utils.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/v21_learned_active_master_solver.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/surrogate.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/model.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/__init__.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/v1_solver.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/v5_solver.py",
                    ROOT / "experiment_capital_budgeting/src/capital_budgeting/v5_terminal_audit.py",
                    ROOT / "experiments/cnas_minmax_20261205_v4/__init__.py",
                    ROOT / "experiments/cnas_repaired_20261205_v3/contract.py",
                    ROOT / "experiments/cnas_minmax_20261205_v4/controller.py"]
    source_paths += [ROOT / "experiments/cnas_repaired_20261205_v3/owned_process.py",
                     ROOT / "experiments/cnas_repaired_20261205_v3/timing.py"]
    protocol_validation_started = clock()
    sources = {path.relative_to(ROOT).as_posix():checksum(path) for path in source_paths}
    protocol = None
    if args.protocol:
        protocol = json.loads(args.protocol.read_text(encoding="utf-8-sig"))
        validate_protocol(protocol,args.stage,args.capacity,args.lower_target,sources)
        if args.plan is not None and checksum(args.plan)!=protocol["plan_sha256"]:
            raise ValueError("Supplied campaign plan differs from frozen protocol identity")
    protocol_validation_seconds = clock()-protocol_validation_started
    record = dict(schema_version="cnas_calibrated_capital_attempt_v2", app="capital", stage=args.stage,
                  implementation_source_version="cnas_minmax_20261205_v4",
                  lower_target=args.lower_target,block_cap=args.capacity,minmax_band=[args.lower_target,args.capacity],
                  minmax_rule_path=protocol.get("minmax_rule_path") if protocol else None,
                  minmax_rule_sha256=protocol.get("minmax_rule_sha256") if protocol else None,
                  instance_id=None,size=None,seed=None,
                  started_utc=started_utc, source_sha256=sources, settings=asdict(settings),
                  protocol_sha256=checksum(args.protocol) if args.protocol else None,
                  input_path=str(args.instance.resolve()), input_sha256=None,
                  artifact_path=str(args.artifact.resolve()),
                  checkpoint_sha256={},
                  execution_status="error", algorithm_status=None, result=None, error=None,
                  timing=dict(process_import_seconds=None, input_load_seconds=None, model_load_seconds=None,
                              shared_protocol_validation_seconds=protocol_validation_seconds,
                              algorithm_wall_seconds=None, total_online_seconds=None,
                              serialization_seconds=None, process_wall_seconds=None),
                  timing_semantics=dict(online_starts_before_instance_input=True,
                      model_load_included_in_online=True, cold_imports_excluded_from_online=True,
                      deadline_is_monotonic=True, instance_online_limit_seconds=600,
                      process_exit_wall_requires_external_observer=True,
                      native_total_online_excludes_final_persistence=True,
                      completion_sidecar_online_includes_native_record_write=True,
                      serialization_seconds_measures_encoding_not_final_file_write=True))
    atomic(marker, dict(started_utc=started_utc,pid=os.getpid(),source_sha256=sources,
                        input_sha256=record["input_sha256"], settings=asdict(settings),
                        lower_target=args.lower_target,block_cap=args.capacity,minmax_band=[args.lower_target,args.capacity]))
    online_started = None
    online_clock = None
    try:
        record["checkpoint_sha256"] = {name:checksum(args.artifact/name) for name in
            ("architecture.json","scalers.json","best_model_state.pt")}
        if instance_loader is None or surrogate_loader is None or solver is None:
            import gurobipy as gp
            import torch
            from capital_budgeting.problem import load_instance
            from capital_budgeting.surrogate import CapitalBudgetingSurrogate
            from capital_budgeting.minmax_solver_20261205_v4 import solve_minmax_capital
            if runtime and not Path(gp.__file__).resolve().is_relative_to(runtime):
                raise ValueError("Requested approved Gurobi runtime was not actually selected")
            record["runtime"] = dict(gurobi=gp.gurobi.version(),gurobipy_path=gp.__file__,
                                     torch=torch.__version__,python=sys.version)
            instance_loader = instance_loader or load_instance
            surrogate_loader = surrogate_loader or CapitalBudgetingSurrogate
            solver = solver or solve_minmax_capital
        record["timing"]["process_import_seconds"] = clock()-process_started
        if clock is time.perf_counter:
            from experiments.cnas_repaired_20261205_v3.timing import OnlineClock
            online_clock=OnlineClock(output.with_name(output.name+".online_clock.json"),600.)
            online_started=online_clock.started_ns/1e9
            deadline=online_clock.deadline_ns/1e9
            record["online_clock"]=dict(online_clock.record)
        else:
            online_started=clock();deadline=online_started+600.
            record["online_clock"]=dict(clock_id="injected_test_clock",configured_seconds=600.)
        record["online_started_monotonic"], record["online_deadline_monotonic"] = online_started, deadline
        before = clock()
        record["input_sha256"] = checksum(args.instance)
        instance = instance_loader(args.instance)
        record.update(instance_id=f"n{instance.n_items}_seed{instance.seed}",size=instance.n_items,seed=instance.seed)
        record["timing"]["input_load_seconds"] = clock()-before
        if clock() >= deadline:
            record.update(execution_status="completed",algorithm_status="budget",
                          result=dict(schema_version="cnas_calibrated_capital_result_v2",status="budget",
                              phase="instance_setup_budget",algorithm_entered=False,
                              lower_target=args.lower_target,block_cap=args.capacity,minmax_band=[args.lower_target,args.capacity],band_events=[],
                              termination_reason="deadline_during_instance_setup",primary_decision=None,
                              archive={},settings=asdict(settings),reference_scale=None,fingerprint=None))
        else:
            before = clock()
            surrogate = surrogate_loader(args.artifact, instance)
            record["timing"]["model_load_seconds"] = clock()-before
            archived = json.loads(args.scale_record.read_text(encoding="utf-8-sig")) if args.scale_record else None
            if clock() >= deadline:
                record.update(execution_status="completed",algorithm_status="budget",
                    result=dict(schema_version="cnas_calibrated_capital_result_v2",status="budget",
                        phase="instance_setup_budget",algorithm_entered=False,
                        lower_target=args.lower_target,block_cap=args.capacity,minmax_band=[args.lower_target,args.capacity],band_events=[],
                        termination_reason="deadline_during_instance_model_setup",primary_decision=None,
                        archive={},settings=asdict(settings),reference_scale=None,fingerprint=None))
            else:
                before = clock()
                result = solver(instance, surrogate, settings, lower_target=args.lower_target,archived_scale=archived,
                                online_started=online_started, deadline=deadline, clock=clock)
                record["timing"]["algorithm_wall_seconds"] = clock()-before
                if (result.get("lower_target") != args.lower_target or result.get("block_cap") != args.capacity
                        or result.get("minmax_band") != [args.lower_target,args.capacity]):
                    raise ValueError("invariant_violation: returned MIN/MAX band differs from the configured solver")
                result["minmax_rule_path"] = record["minmax_rule_path"]
                result["minmax_rule_sha256"] = record["minmax_rule_sha256"]
                record.update(execution_status="completed",algorithm_status=result["status"],result=result)
        record["timing"]["total_online_seconds"] = clock()-online_started
        record["deadline_overrun_seconds"] = max(0.0,clock()-deadline)
    except Exception as exc:
        record["algorithm_status"] = "invariant_violation" if "invariant_violation" in str(exc) else "execution_error"
        record["error"] = dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc())
    if online_started is not None:
        record["timing"]["total_online_seconds"] = clock()-online_started
        record["deadline_overrun_seconds"] = max(0.0,clock()-deadline)
    record["finished_utc"] = utc()
    before = clock()
    # Measure a representative complete encoding, then persist that measured
    # boundary in the final immutable record. File-write latency remains within
    # process wall and is not presented as algorithm optimization time.
    json.dumps(clean(record),allow_nan=False)
    record["timing"]["serialization_seconds"] = clock()-before
    record["timing"]["worker_elapsed_before_final_write_seconds"] = clock()-process_started
    atomic(output,record)
    serialization_through_write=clock()-before
    atomic(output.with_name(output.name+".complete.json"),dict(result_sha256=checksum(output),
        lower_target=args.lower_target,block_cap=args.capacity,minmax_band=[args.lower_target,args.capacity],
        minmax_rule_path=record["minmax_rule_path"],minmax_rule_sha256=record["minmax_rule_sha256"],
        finished_utc=record["finished_utc"],execution_status=record["execution_status"],
        algorithm_status=record["algorithm_status"],
        serialization_and_native_file_write_seconds=serialization_through_write,
        online_through_native_write_seconds=(clock()-online_started if online_started is not None else None),
        deadline_overrun_through_native_write_seconds=(max(0.0,clock()-deadline) if online_started is not None else None),
        process_exit_wall_seconds=None,
        timing_boundary="Native complete record written; final completion-marker write and OS process exit require external observer"))
    if online_clock is not None:
        online_clock.finish()
    print(json.dumps(dict(output=str(output),execution_status=record["execution_status"],algorithm_status=record["algorithm_status"])))
    return 0 if record["execution_status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
