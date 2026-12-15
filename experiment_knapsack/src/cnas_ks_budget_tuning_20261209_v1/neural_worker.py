"""Owned persistent numerical transport for ORIGINAL frozen KS model/evaluator.

The adversarial schedule, Julia RNG, starts, gradients and step choices remain
in the literal deployed V7 run_lp_ascent function. This process only evaluates
the original StrictFixedXEvaluator and its original batched-gradient backend.
No optimizer is imported. Requests/results use stdout JSON, diagnostics stderr.
"""
import contextlib
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


class OriginalWorker:
    def __init__(self, model_root):
        import numpy as np
        import torch
        import joblib
        self.np, self.torch, self.joblib = np, torch, joblib
        torch.set_num_threads(1)
        self.training = module('cnas_v2_original_training', ROOT/'experiment_knapsack/scripts/second_stage_deepset/py_training_deepset_all_sizes.py')
        sys.modules['__main__'].OnlineMinMaxScaler = self.training.OnlineMinMaxScaler
        self.backend = module('cnas_v2_original_fixed_x', ROOT/'experiment_knapsack/scripts/aro/gap_reduction_fixedx_fast_v6/fixed_x_deepset_backend.py')
        self.batch = module('cnas_v2_original_batch', ROOT/'experiment_knapsack/scripts/aro/gap_reduction_fixedx_batchrestart_v7/batch_restart_backend.py')
        self.model_root = Path(model_root)
        self.bundles = {}
        self.evaluator = None

    def load_size(self, n):
        if n not in self.bundles:
            folder = self.model_root/f'size_{n}'
            cfg = json.loads((folder/'config.json').read_text())
            if cfg['target_column'] != 'second_stage_obj':
                raise ValueError('Original target no longer recourse-only second_stage_obj')
            params = cfg['nn_params']
            model = self.training.Neur2RODeepSet(**{key: params[key] for key in (
                'x_in_dim','xi_in_dim','phi_x_dims','rho_x_dims','phi_xi_dims','rho_xi_dims','value_dims')},
                aggregation=cfg.get('aggregation','sum'))
            model.load_state_dict(self.torch.load(folder/'best_model.pth',map_location='cpu',weights_only=True))
            model.eval()
            self.bundles[n] = dict(model=model,spec=json.loads((folder/'onnx_io_spec.json').read_text())['feature_order'],
                xs=self.joblib.load(folder/'x_set_scaler.pkl'),xis=self.joblib.load(folder/'xi_set_scaler.pkl'),
                ys=self.joblib.load(folder/'output_scaler.pkl'),
                hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()})
        return self.bundles[n]

    def prepare(self, instance, x):
        if self.evaluator is not None:
            self.evaluator.close()
        np=self.np;torch=self.torch;n=len(x);b=self.load_size(n)
        if any(v not in (0,1) for v in x):
            raise ValueError('Unvalidated binary decision')
        columns={k:np.asarray(instance[k],dtype=np.float64) for k in ('f','p_bar','t','p_hat','w')}
        columns.update(x=np.asarray(x,dtype=np.float64),uncertainty=np.zeros(n),
            original_capacity=np.full(n,instance['C']),gamma=np.full(n,instance['budget_uncertainity_parameter']))
        scaled=b['xs'].transform(np.column_stack([columns[k] for k in b['spec']['x_vars']]))
        scaled[:,b['spec']['x_vars'].index('x')]=x
        self.base=b['xis'].transform(np.column_stack([columns[k] for k in b['spec']['xi_vars']]))
        self.col=b['spec']['xi_vars'].index('uncertainty')
        self.offset=float(b['xis'].min_[self.col])
        self.span=max(float(b['xis'].max_[self.col]-b['xis'].min_[self.col]),1e-8)
        mask=torch.ones((1,n),dtype=torch.float32)
        xb=torch.from_numpy(scaled[None])
        parity=self.backend.validate_split_forward_parity(b['model'],xb,torch.from_numpy(self.base[None]),mask,mask)
        self.evaluator=self.backend.StrictFixedXEvaluator(b['model'],xb,mask,mask)
        self.first=float(sum((instance['f'][j]-instance['p_bar'][j])*x[j] for j in range(n)))
        self.bundle=b
        return dict(base=self.base.tolist(),column=self.col+1,offset=self.offset,span=self.span,
            split_full_parity=parity,hashes=b['hashes'])

    def features(self, points):
        np=self.np
        batch=np.repeat(self.base[None],len(points),axis=0)
        batch[:,:,self.col]=((np.asarray(points,dtype=np.float64)-self.offset)/self.span).astype(np.float32)
        return batch

    def handle(self, request):
        op=request['op']
        if op=='load':
            b=self.load_size(request['size']);return dict(hashes=b['hashes'])
        if op=='prepare':
            return self.prepare(request['instance'],request['x'])
        if op=='outputs':
            scores=self.evaluator.outputs_from_numpy(self.features(request['points']))
            return dict(scores=scores.tolist(),total_scores=(self.bundle['ys'].inverse_transform(scores.reshape(-1,1)).reshape(-1).astype(self.np.float64)+self.first).tolist(),
                contract=self.evaluator.contract_stats())
        if op=='gradients':
            scores,grad=self.batch.outputs_and_uncertainty_gradients(self.evaluator,self.features(request['points']),
                self.col,len(self.base),self.span)
            return dict(scores=scores.tolist(),gradients=grad.tolist())
        raise ValueError('Unknown numerical request')


def main():
    started=time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        worker=OriginalWorker(sys.argv[1])
    print(json.dumps(dict(ready=True,shared_runtime_load_seconds=time.perf_counter()-started)),flush=True)
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if request['op']=='close':break
            started=time.perf_counter()
            with contextlib.redirect_stdout(sys.stderr):
                result=worker.handle(request)
            print(json.dumps(dict(ok=True,result=result,elapsed_seconds=time.perf_counter()-started),allow_nan=False),flush=True)
        except Exception as exc:
            print(json.dumps(dict(ok=False,error=type(exc).__name__+': '+str(exc))),flush=True)


if __name__=='__main__':
    main()
