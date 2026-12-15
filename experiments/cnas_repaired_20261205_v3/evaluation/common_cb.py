"""Common finite-domain CB evaluation; no optimizer imports until CLI execution.

The identical exact union is formed before evaluating any compared decision.
Only a complete set of valid pointwise intervals supports the full-union
interval. This module never adds a scenario to an online algorithm archive.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
DEFAULT_CORE=Path(__file__).with_name('common_uniform_core_g0_v1.json')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def exact_point(values):
    values=tuple(float(v) for v in values)
    if len(values)!=4 or any(not math.isfinite(v) or v < -1 or v > 1 for v in values):
        raise ValueError('Common CB coordinates must already be checked/repaired in [-1,1]^4')
    return tuple(0.0 if v==0 else v for v in values)


def point_id(problem_fingerprint, point):
    point=exact_point(point)
    return hashlib.sha256(str(problem_fingerprint).encode()+b'\0'+b''.join(struct.pack('<d',v) for v in point)).hexdigest()


def decision_id(x):
    x=tuple(x)
    if not x or any(v not in (0,1) or isinstance(v,bool) for v in x):
        raise ValueError('Evaluation requires an explicitly canonical binary decision')
    return hashlib.sha256(bytes(int(v) for v in x)).hexdigest()


def make_union(problem_fingerprint, core, *, references=(), admitted=()):
    """No rounded dedup; exact IDs retain provenance from every method/cap."""
    if len(core['uniform_core'])!=10000 or {exact_point(v) for v in core['corners']}!=set(itertools.product((-1.,1.),repeat=4)):
        raise ValueError('Frozen 10000 core and all16 corners are mandatory')
    by_id={}; raw_count=0
    sources=[(v,{'kind':'uniform_core','seed':10000,'index':i}) for i,v in enumerate(core['uniform_core'])]
    sources += [(v,{'kind':'box_corner','index':i}) for i,v in enumerate(core['corners'])]
    for group,name in ((references,'saved_reference'),(admitted,'new_admitted')):
        for i,row in enumerate(group):
            if 'xi' not in row:raise ValueError('Scenario provenance record missing xi')
            sources.append((row['xi'],dict(kind=name,index=i,provenance=row.get('provenance',row.get('source')))))
    for coords,provenance in sources:
        point=exact_point(coords);sid=point_id(problem_fingerprint,point);raw_count+=1
        if sid not in by_id:by_id[sid]=dict(scenario_id=sid,xi=list(point),provenance=[])
        elif tuple(by_id[sid]['xi'])!=point:raise ValueError('Scenario digest collision')
        by_id[sid]['provenance'].append(provenance)
    # Stable order independent of method enumeration; full domain hash includes
    # exact coordinates/problem scope, not mutable provenance labels.
    scenarios=[by_id[k] for k in sorted(by_id)]
    domain_sha=digest(dict(problem_fingerprint=problem_fingerprint,
                           scenario_ids=[v['scenario_id'] for v in scenarios]))
    return dict(schema_version='cb_common_exact_union_v1',problem_fingerprint=problem_fingerprint,
                domain_sha256=domain_sha,planned_points=len(scenarios),raw_points=raw_count,
                uniform_points=10000,all_box_corners=16,exact_deduplication=True,
                objective_scope='finite_common_union_only_not_full_box',scenarios=scenarios)


def safe_json(value):
    if is_dataclass(value):value=asdict(value)
    if isinstance(value,dict):return {str(k):safe_json(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [safe_json(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    if hasattr(value,'item'):return safe_json(value.item())
    return value


def validate_endpoint_identity(ep,x,row,problem_fingerprint):
    metadata=ep.metadata
    if (metadata.get('scenario_id')!=row['scenario_id']
            or tuple(metadata.get('x',()))!=x
            or metadata.get('instance_fingerprint')!=problem_fingerprint
            or exact_point(metadata.get('xi',()))!=exact_point(row['xi'])):
        raise ValueError('invariant_violation: original recourse endpoint identity differs from exact evaluated pair')
    if math.isnan(ep.lower) or math.isnan(ep.upper) or ep.lower>ep.upper:
        raise ValueError('invariant_violation: inverted or NaN point interval')


def evaluate_decision(adapter_factory, x, union, *, evaluation_fingerprint, clock=time.monotonic,
                      cache=None, posthoc_seconds=300.0, progress_callback=None, started=None):
    """Use a fresh posthoc adapter; all decision-specific setup consumes300s.

    adapter_factory is lazy. Its evaluate_point returns the controller Endpoint
    contract and independently validates original primal actions. This routine
    cannot certify the entire box, irrespective of OPTIMAL point statuses.
    """
    if posthoc_seconds!=300:raise ValueError('Frozen CB posthoc allowance is300seconds')
    started=clock() if started is None else started
    if started>clock():raise ValueError('Posthoc start cannot be in the future')
    deadline=started+posthoc_seconds
    x=tuple(x);did=decision_id(x)
    if not evaluation_fingerprint:raise ValueError('Frozen evaluator fingerprint required')
    adapter=adapter_factory()
    if adapter.fingerprint!=union['problem_fingerprint']:
        raise ValueError('Evaluation problem fingerprint differs from common domain')
    if tuple(adapter.validate_decision(x))!=x:
        raise ValueError('Adapter altered the canonical evaluation decision')
    if len(getattr(adapter,'archive',{})):
        raise ValueError('Use a fresh posthoc adapter, not an online archive')
    feasible=adapter.robust_feasibility(x)
    base=dict(schema_version='cb_common_decision_interval_v1',decision_id=did,x=x,
              problem_fingerprint=adapter.fingerprint,domain_sha256=union['domain_sha256'],
              evaluator_fingerprint=evaluation_fingerprint,objective_units='original_total_adverse_loss',
              scope='finite_common_union_only_not_full_box',planned_points=union['planned_points'],
              posthoc_seconds=posthoc_seconds,online_time_included=False,
              eligible_robust_feasible=bool(feasible.get('feasible')),robust_feasibility=feasible)
    if not feasible.get('feasible'):
        return safe_json(dict(base,status='decision_ineligible_robust_feasibility',complete=False,
                              lower=None,upper=None,covered_points=0,elapsed_seconds=clock()-started,point_records=[]))
    cache={} if cache is None else cache
    point_records=[];covered=0;lower_revenues=[];upper_revenues=[];unresolved=[];status='completed'
    for row in union['scenarios']:
        if clock()>=deadline:status='budget';break
        sid=row['scenario_id'];key=(adapter.fingerprint,evaluation_fingerprint,did,sid)
        ep=cache.get(key);hit=ep is not None
        try:
            if ep is None:
                ep=adapter.evaluate_point(x,row['xi'],deadline,refinement=0)
                cache[key]=ep
            validate_endpoint_identity(ep,x,row,adapter.fingerprint)
            complete=ep.feasible is True and math.isfinite(ep.lower) and math.isfinite(ep.upper)
            # At most one precision escalation within the same fixed allowance.
            if not complete and ep.feasible is not False and clock()<deadline:
                ep=adapter.evaluate_point(x,row['xi'],deadline,refinement=1)
                cache[key]=ep
                validate_endpoint_identity(ep,x,row,adapter.fingerprint)
                complete=ep.feasible is True and math.isfinite(ep.lower) and math.isfinite(ep.upper)
            if ep.feasible is False:
                # Analytic robust budget plus y=0 proves recourse feasibility.
                raise ValueError('invariant_violation: recourse infeasible contradicts checked robust CB decision')
            if complete:
                covered+=1;lower_revenues.append(ep.lower);upper_revenues.append(ep.upper)
            else:unresolved.append(sid)
            point_records.append(dict(scenario_id=sid,xi=row['xi'],cache_hit=hit,complete=complete,
                                      revenue_lower=ep.lower,revenue_upper=ep.upper,endpoint=ep))
            if progress_callback is not None:
                progress_callback(safe_json(point_records[-1]))
        except TimeoutError:
            status='budget';break
    if getattr(adapter,'archive',{}):
        raise ValueError('Posthoc evaluation mutated an online admission archive')
    elapsed=clock()-started
    complete=covered==union['planned_points'] and len(point_records)==union['planned_points']
    lo=min(lower_revenues) if complete else None
    hi=min(upper_revenues) if complete else None
    if complete and lo>hi:raise ValueError('invariant_violation: inverted finite-union revenue interval')
    if not complete and status=='completed':status='evaluation_unresolved'
    return safe_json(dict(base,status=status,complete=complete,covered_points=covered,
                          attempted_points=len(point_records),unresolved_scenario_ids=unresolved,
                          lower=-hi if complete else None,upper=-lo if complete else None,
                          revenue_lower=lo,revenue_upper=hi,
                          absolute_width=hi-lo if complete else None,
                          partial_observed_domain_revenue_lower=min(lower_revenues) if lower_revenues else None,
                          partial_observed_domain_revenue_upper=min(upper_revenues) if upper_revenues else None,
                          partial_information_scope='Only completed evaluated subset; never a complete-union lower endpoint.',
                          elapsed_seconds=elapsed,cooperative_overrun_seconds=max(0.,elapsed-posthoc_seconds),
                          point_records=point_records))


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(safe_json(value),sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('Refusing to overwrite existing evaluation artifact '+str(path))
        return
    temp=path.with_name(path.name+'.tmp');temp.write_bytes(data);temp.replace(path)


def cli():
    ap=argparse.ArgumentParser(description='Evaluate explicit canonical CB decisions on one common exact finite union.')
    ap.add_argument('--job',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--validate-only',action='store_true',help='Validate/hash inputs and construct domain; no optimizer import.')
    args=ap.parse_args();job=json.loads(args.job.read_text(encoding='utf-8'))
    if job.get('schema_version')!='cb_common_union_job_v1':raise ValueError('Wrong explicit evaluation job schema')
    for path,expected in job['required_source_sha256'].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=expected:raise ValueError('Frozen source mismatch '+path)
    instance_path=ROOT/job['instance_path']
    if hashlib.sha256(instance_path.read_bytes()).hexdigest()!=job['instance_sha256']:raise ValueError('Changed instance input')
    core_path=ROOT/job.get('core_path',str(DEFAULT_CORE.relative_to(ROOT)))
    if hashlib.sha256(core_path.read_bytes()).hexdigest()!=job['core_sha256']:raise ValueError('Changed common uniform core')
    core=json.loads(core_path.read_text());job_sha=digest(job)
    union=make_union(job['problem_fingerprint'],core,references=job.get('reference_scenarios',()),admitted=job.get('admitted_scenarios',()))
    write_json(args.output_dir/'union.json',union)
    if args.validate_only:
        write_json(args.output_dir/'validation.json',dict(status='validated_no_optimizer',job_sha256=job_sha,
                   domain_sha256=union['domain_sha256'],planned_decisions=len(job['decisions']),planned_points=union['planned_points']))
        return
    if 'runtime_site_packages' in job:
        sys.path.insert(0,str(ROOT/job['runtime_site_packages']))
    sys.path.insert(0,str(ROOT/'experiment_capital_budgeting/src'))
    sys.path.insert(0,str(ROOT))
    from capital_budgeting.problem import load_instance
    from capital_budgeting.repaired_contract_20261205_v3 import CalibratedCapitalSettings
    from capital_budgeting.repaired_solver_20261205_v3 import CalibratedCapitalAdapter
    instance=load_instance(instance_path)
    settings=CalibratedCapitalSettings(block_capacity=int(job['settings_block_capacity']))
    def factory():return CalibratedCapitalAdapter(instance,None,settings)
    cache={};unique={};labels=[]
    for row in job['decisions']:
        if row.get('x') is None:
            labels.append(dict(label=row['label'],available=False));continue
        x=tuple(row['x']);did=decision_id(x)
        unique[did]=x;labels.append(dict(label=row['label'],available=True,decision_id=did,source=row.get('source')))
    results={};fatal_error=None
    for did,x in sorted(unique.items()):
        dest=args.output_dir/f'decision_{did}.json'
        if dest.exists():
            record=json.loads(dest.read_text())
            if record.get('job_sha256')!=job_sha or record.get('domain_sha256')!=union['domain_sha256']:
                raise ValueError('Incompatible existing decision evaluation')
        else:
            begun=time.monotonic()
            checkpoint=args.output_dir/f'decision_{did}.started.json'
            if checkpoint.exists():
                raise ValueError('Preserved interrupted evaluation exists; use an explicit fresh retry directory with the identical frozen job')
            write_json(checkpoint,dict(job_sha256=job_sha,decision_id=did,domain_sha256=union['domain_sha256'],
                       started_utc=datetime.now(timezone.utc).isoformat(),state='in_progress_not_terminal'))
            progress=args.output_dir/f'decision_{did}.points.jsonl'
            counters={'attempted':0,'covered':0}
            try:
                with progress.open('x',encoding='utf-8') as stream:
                    def on_point(row):
                        counters['attempted']+=1;counters['covered']+=int(row['complete'])
                        stream.write(json.dumps(dict(job_sha256=job_sha,decision_id=did,**row),sort_keys=True,allow_nan=False)+'\n')
                        if counters['attempted']%32==0:stream.flush()
                    record=evaluate_decision(factory,x,union,evaluation_fingerprint=job['evaluation_fingerprint'],
                                             cache=cache,progress_callback=on_point,started=begun)
            except BaseException as error:
                fatal_error=error
                record=dict(schema_version='cb_common_decision_interval_v1',status=('invariant_violation'
                            if 'invariant_violation' in str(error) else 'execution_error'),complete=False,
                            objective_units='original_total_adverse_loss',lower=None,upper=None,
                            revenue_lower=None,revenue_upper=None,decision_id=did,x=x,
                            problem_fingerprint=job['problem_fingerprint'],domain_sha256=union['domain_sha256'],
                            evaluator_fingerprint=job['evaluation_fingerprint'],eligible_robust_feasible=None,
                            covered_points=counters['covered'],attempted_points=counters['attempted'],
                            planned_points=union['planned_points'],elapsed_seconds=time.monotonic()-begun,
                            posthoc_seconds=300,online_time_included=False,phase='posthoc_common_union',
                            error_type=type(error).__name__,error=str(error),
                            partial_checkpoint=str(progress),scope='finite_common_union_only_not_full_box')
            record.update(job_sha256=job_sha,decision_sources=[r for r in labels if r.get('decision_id')==did])
            record['required_source_sha256']=job['required_source_sha256']
            write_json(dest,record)
        results[did]={k:v for k,v in record.items() if k!='point_records'}
        if fatal_error is not None:break
    write_json(args.output_dir/'summary.json',dict(schema_version='cb_common_union_summary_v1',job_sha256=job_sha,
               domain_sha256=union['domain_sha256'],planned_decision_labels=len(labels),unique_decisions=len(unique),
               labels=labels,decisions=results,posthoc_seconds_per_unique_decision=300,
               complete=sum(v['complete'] for v in results.values()),scope='finite_common_union_only_not_full_box'))
    if fatal_error is not None:
        raise RuntimeError('Posthoc evaluation stopped; immutable failure and partial checkpoint preserved') from fatal_error


if __name__=='__main__':cli()
