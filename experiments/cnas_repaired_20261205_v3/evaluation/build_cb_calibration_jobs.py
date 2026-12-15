"""Solver-free bridge from canonical30 CB pilot records to common evaluation.

Only the actual typed primary return is evaluated. Every cap's admitted
archive enters one domain. Missing/failed/no-primary arms stay in all counts.
Hashes/identities are checked before any evaluation job is emitted.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys

_REPO=Path(__file__).resolve().parents[3]
if str(_REPO) not in sys.path:sys.path.insert(0,str(_REPO))

from experiments.cnas_repaired_20261205_v3.evaluation.common_cb import (
    ROOT,DEFAULT_CORE,digest,decision_id,point_id,exact_point,write_json)

TERMINAL={'completed','error','process_timeout','interrupted'}


def file_sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def path_in_repo(value):
    path=Path(value)
    return path if path.is_absolute() else ROOT/path


def load_hashed(value,expected):
    path=path_in_repo(value)
    if file_sha(path)!=expected:raise ValueError('Referenced artifact hash differs: '+str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def original_cb_fingerprint(path):
    """Pure-data transcription of adapter's declared original problem identity.

    Verified against the actual original adapter constructor firstpilot
    CB_n10_xi4_s53 (G2 constructor-only receipt). Every available native result
    must ALSO match this fingerprint, so changes cannot silently drift.
    """
    rows=[line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    seed,n,q,budget,max_loan=map(float,rows[0]);n,q=int(n),int(q)
    if len(rows)!=3+2*n:raise ValueError('Bad original CB text input')
    d=dict(seed=int(seed),n_items=n,xi_dim=q,budget=budget,max_loan=max_loan,
           c_bar=list(map(float,rows[1])),r_bar=list(map(float,rows[2])),
           phi=[list(map(float,v)) for v in rows[3:3+n]],
           psi=[list(map(float,v)) for v in rows[3+n:]],k=.8,loans=False)
    d.update(domain='original binary first/second stages; no loans; [-1,1]^4',
             objective='MAX first-stage revenue plus discounted recourse revenue')
    return hashlib.sha256(json.dumps(d,sort_keys=True,allow_nan=False).encode()).hexdigest()


def verify_context(context):
    if not context.get('protocol_sha256') or not context.get('evaluation_fingerprint'):
        raise ValueError('Frozen protocol/evaluator identity required')
    required=context.get('required_source_sha256')
    if not isinstance(required,dict) or not required:
        raise ValueError('Frozen evaluation source hashes required')
    for path,expected in required.items():
        if file_sha(path_in_repo(path))!=expected:raise ValueError('Frozen evaluation source changed '+path)
    core=path_in_repo(context.get('core_path',str(DEFAULT_CORE.relative_to(ROOT))))
    if file_sha(core)!=context['core_sha256']:raise ValueError('Frozen common core changed')


def read_arms(plan,records_dir,context):
    verify_context(context)
    if plan.get('schema_version')!='cb_calibration_plan_v1' or len(plan['arms'])!=30:
        raise ValueError('Expected the exact preregistered30 CB arms')
    result={}
    for arm in plan['arms']:
        path=Path(records_dir)/(arm['arm_id']+'.json')
        record=json.loads(path.read_text())
        if record.get('schema_version')!='cnas_cb_calibration_arm_record_v2':raise ValueError('Wrong canonical arm schema')
        for name in ('arm_id','instance_id','reference_scale','input_sha256'):
            if record.get(name)!=arm[name]:raise ValueError('Preregistered arm identity/scale differs: '+name)
        if record.get('capacity')!=arm['K'] or record.get('protocol_sha256')!=context['protocol_sha256']:
            raise ValueError('Wrong capacity or protocol identity')
        if record.get('execution_status') not in TERMINAL:raise ValueError('All30 actual terminal arm records required')
        expected_input=path_in_repo(arm['input_path'])
        if file_sha(expected_input)!=arm['input_sha256']:raise ValueError('Changed development input')
        native=None;setup_budget=False
        if record.get('native_record_path'):
            wrapper=load_hashed(record['native_record_path'],record['native_record_sha256'])
            if wrapper.get('schema_version')!='cnas_calibrated_capital_attempt_v2':raise ValueError('Wrong native attempt schema')
            if (wrapper.get('settings',{}).get('block_capacity')!=record['capacity']
                    or wrapper.get('input_sha256')!=record['input_sha256']
                    or wrapper.get('protocol_sha256')!=record['protocol_sha256']):
                raise ValueError('Native wrapper input/protocol/capacity differs from canonical frozen arm')
            native=wrapper.get('result')
            if native is not None:
                if native.get('schema_version')!='cnas_calibrated_capital_result_v2':raise ValueError('Wrong native result schema')
                setup_budget=(native.get('phase')=='instance_setup_budget' and native.get('algorithm_entered') is False)
                if setup_budget:
                    if (native.get('status')!='budget' or record.get('algorithm_status')!='budget'
                            or native.get('primary_decision') is not None or native.get('archive')!={}
                            or native.get('reference_scale') is not None or native.get('fingerprint') is not None
                            or native.get('settings',{}).get('block_capacity')!=record['capacity']):
                        raise ValueError('Inconsistent explicitly typed setup-budget result')
                    # No decision, archive or bound is inferred from unavailable
                    # metadata. Canonical input/protocol/scale remain verified.
                    native=None
                elif (native.get('reference_scale')!=record['reference_scale'] or native['settings']['block_capacity']!=record['capacity']
                        or native['fingerprint']!=original_cb_fingerprint(expected_input)
                        or native.get('status')!=record.get('algorithm_status')):
                    raise ValueError('Native result scope/status differs from canonical frozen arm')
                if native is not None and native.get('primary_decision') is not None and native.get('primary_robust_feasibility',{}).get('feasible') is not True:
                    raise ValueError('invariant_violation: typed primary lacks original robust feasibility')
            elif record['execution_status']=='completed':raise ValueError('Completed arm has no native typed result')
        elif record['execution_status']=='completed':raise ValueError('Completed arm missing native artifact')
        if record.get('completion_record_path'):
            load_hashed(record['completion_record_path'],record['completion_record_sha256'])
        result[(record['instance_id'],record['capacity'])]=dict(canonical=record,native=native,
                   native_setup_budget=setup_budget,canonical_path=str(path.resolve().relative_to(ROOT)),canonical_sha256=file_sha(path))
    if len(result)!=30:raise ValueError('Duplicated/missing pilot arms')
    return result


def build_jobs(plan,records_dir,context,output_dir):
    arms=read_arms(plan,records_dir,context);output_dir=Path(output_dir)
    jobs=[]
    for sid in sorted({k[0] for k in arms}):
        scheduled=[a for a in plan['arms'] if a['instance_id']==sid]
        first=scheduled[0];fp=original_cb_fingerprint(path_in_repo(first['input_path']))
        decisions=[];admitted=[]
        for cap in (8,16,32):
            entry=arms[(sid,cap)];r,n=entry['canonical'],entry['native']
            provenance=dict(capacity=cap,arm_id=r['arm_id'],canonical_record_sha256=entry['canonical_sha256'],
                            native_record_path=r.get('native_record_path'),native_record_sha256=r.get('native_record_sha256'))
            primary=n.get('primary_decision') if n else None
            if primary is not None:
                x=tuple(primary['x']);decision_id(x)
                provenance.update(accepted_pool_version=primary['pool_version'],accepted_pool_ids=primary['pool_ids'],accepted_level=primary['z'],
                                  final_pool_version=n.get('pool_version'),accepted_for_current_pool=n.get('accepted_for_current_pool'))
            else:x=None
            decisions.append(dict(label='K'+str(cap),x=x,source=deepcopy(provenance)))
            if n:
                for archive_id,coords in sorted(n['archive'].items()):
                    coords=exact_point(coords)
                    if point_id(fp,coords)!=archive_id:raise ValueError('Exact admitted archive identity differs')
                    admitted.append(dict(xi=coords,provenance=dict(provenance,archive_id=archive_id,
                                          archive_provenance=n.get('archive_provenance',{}).get(archive_id))))
        references=context.get('reference_scenarios_by_instance',{}).get(sid,[])
        job=dict(schema_version='cb_common_union_job_v1',instance_id=sid,
                 instance_path=first['input_path'],instance_sha256=first['input_sha256'],problem_fingerprint=fp,
                 settings_block_capacity=8,core_path=context.get('core_path',str(DEFAULT_CORE.relative_to(ROOT))),
                 core_sha256=context['core_sha256'],evaluation_fingerprint=context['evaluation_fingerprint'],
                 required_source_sha256=context['required_source_sha256'],
                 decisions=decisions,reference_scenarios=references,admitted_scenarios=admitted,
                 online_protocol_sha256=context['protocol_sha256'],
                 evaluation_scope='all three actual pilot cap archives; only actual primary returns; one common finite union',
                 adapter_capacity_scope='Explicit8 is one calibration candidate; no application master is built in posthoc evaluation.')
        if context.get('runtime_site_packages'):job['runtime_site_packages']=context['runtime_site_packages']
        path=output_dir/'jobs'/(sid+'.json');write_json(path,job)
        jobs.append(dict(instance_id=sid,job_path=str(path.resolve().relative_to(ROOT)),job_sha256=digest(job),
                         job_file_sha256=file_sha(path),evaluations_subdirectory=sid,
                         available_primary_labels=[d['label'] for d in decisions if d['x'] is not None]))
    index=dict(schema_version='cb_calibration_common_job_index_v1',planned_instances=10,planned_arms=30,
               protocol_sha256=context['protocol_sha256'],jobs=jobs,
               source_context_sha256=digest(context),no_optimizer_calls=True)
    write_json(output_dir/'job_index.json',index)
    return index


def normalize_records(plan,records_dir,context,job_index,evaluations_dir):
    arms=read_arms(plan,records_dir,context);normalized=[]
    if job_index['protocol_sha256']!=context['protocol_sha256'] or job_index['source_context_sha256']!=digest(context):
        raise ValueError('Common job index and frozen context differ')
    for sid,cap in sorted(arms):
        entry=arms[sid,cap];r,n=entry['canonical'],entry['native']
        primary=n.get('primary_decision') if n else None
        pid=decision_id(primary['x']) if primary else None
        job=next(x for x in job_index['jobs'] if x['instance_id']==sid)
        # An omitted evaluation remains explicit unknown, never zero or success.
        summary_path=Path(evaluations_dir)/sid/'summary.json';evaluation=None
        if summary_path.exists():
            summary=json.loads(summary_path.read_text())
            if summary.get('job_sha256')!=job['job_sha256']:raise ValueError('Evaluation belongs to another job')
            evaluation=summary['decisions'].get(pid) if pid else None
            if evaluation is not None:
                if (evaluation['problem_fingerprint']!=n['fingerprint'] or evaluation['decision_id']!=pid
                        or evaluation['domain_sha256']!=summary['domain_sha256']):
                    raise ValueError('Primary/common evaluation identity differs')
                exact_file=Path(evaluations_dir)/sid/f'decision_{pid}.json'
                actual=json.loads(exact_file.read_text())
                for k,v in evaluation.items():
                    if actual.get(k)!=v:raise ValueError('Summary differs from immutable point evaluation')
                evaluation=dict(evaluation,record_path=str(exact_file.resolve().relative_to(ROOT)),record_sha256=file_sha(exact_file))
        clean=False
        if n and n.get('status')=='no_new_violation_found_by_search' and n.get('iterations'):
            last=n['iterations'][-1]
            clean=(last.get('routine_complete') is True and last.get('terminal_complete') is True
                   and all(v.get('verdict')!='unresolved' for v in last.get('routine_records',[])+last.get('terminal_records',[])))
        normalized.append(dict(instance_id=sid,capacity=cap,reference_scale=r['reference_scale'],
            execution_status=r['execution_status'],algorithm_status=r['algorithm_status'],
            total_online_seconds=r.get('total_online_seconds'),primary_decision_id=pid,
            primary_robust_feasible=n.get('primary_robust_feasibility',{}).get('feasible') if primary else False,
            required_terminal_checks_complete=clean,common_evaluation=evaluation,
            primary_accepted_pool_version=primary.get('pool_version') if primary else None,
            accepted_for_final_pool=n.get('accepted_for_current_pool') if n else None,
            canonical_record_path=entry['canonical_path'],canonical_record_sha256=entry['canonical_sha256'],
            native_setup_budget=entry['native_setup_budget'],
            protocol_sha256=r['protocol_sha256']))
    return dict(schema_version='cb_calibration_selection_records_v1',planned=30,records=normalized,
                protocol_sha256=context['protocol_sha256'],common_job_index_sha256=digest(job_index))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=('build','normalize'),required=True)
    ap.add_argument('--plan',type=Path,required=True);ap.add_argument('--records-dir',type=Path,required=True)
    ap.add_argument('--context',type=Path,required=True);ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--evaluations-dir',type=Path)
    args=ap.parse_args();plan=json.loads(args.plan.read_text());context=json.loads(args.context.read_text())
    if args.mode=='build':
        index=build_jobs(plan,args.records_dir,context,args.output_dir)
        print(json.dumps(dict(status='jobs_prepared_no_optimizer',instances=len(index['jobs']))))
    else:
        if args.evaluations_dir is None:raise ValueError('--evaluations-dir required to normalize')
        index=json.loads((args.output_dir/'job_index.json').read_text())
        records=normalize_records(plan,args.records_dir,context,index,args.evaluations_dir)
        write_json(args.output_dir/'selection_records.json',records)
        print(json.dumps(dict(status='selection_records_prepared_no_optimizer',records=len(records['records']))))


if __name__=='__main__':main()
