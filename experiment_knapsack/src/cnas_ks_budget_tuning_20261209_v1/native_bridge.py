"""Pure bridge to the versioned MIN/MAX state machine; no solver/torch import."""
import math
from copy import deepcopy
from experiments.cnas_ks_budget_tuning_20261209_v1.controller import Controller, Config, Endpoint, MasterResult, CoverResult, MasterBudgetExhausted


class NativeAdapter:
    def __init__(self, description, callbacks):
        self.fingerprint = description['fingerprint']
        self.evaluator_version = 'original_KS_fixed_recourse_v2'
        self.numerical_precision = description['precision']
        self.base_rows = description['base_rows']
        self.base_variables = description['base_variables']
        self.block_rows = {}
        self.block_variables = {}
        self.callbacks = callbacks
        self.description = description

    def _invoke(self, name, *args):
        try:
            return self.callbacks[name](*args)
        except BaseException as exc:
            text = str(exc)
            if 'master_budget_exhausted' in text:
                raise MasterBudgetExhausted(text) from exc
            if 'InterruptException' in text or 'shared deadline' in text:
                raise TimeoutError('shared native deadline: ' + text) from exc
            if 'invariant_violation' in text:
                raise ValueError(text) from exc
            raise

    def add_scenarios(self, ids):
        self.block_rows.update((sid, self.description['block_rows']) for sid in ids)
        self.block_variables.update((sid, self.description['block_variables']) for sid in ids)

    def rank(self, x, ids):
        return dict(self._invoke('rank',list(x),list(ids)))

    def validate_decision(self, x):
        return tuple(self._invoke('validate',list(x)))

    def master_budget_state(self):
        return dict(self._invoke("master_budget"))

    def begin_master_invocation(self):
        return dict(self._invoke("begin_master_invocation"))

    def set_master_refinement(self, refinement):
        self._invoke('refinement',refinement)

    def check_global_gap(self, bound):
        return dict(self._invoke('global',bound))

    def solve(self, active, bound, deadline, guard):
        payload = dict(self._invoke('solve',list(active),bound,guard))
        return MasterResult(tuple(payload['x']), payload['z'], payload['solver_bound'],
                            payload['delta'], payload['eligible'], payload['status'], dict(payload['metadata']))

    def evaluate(self, x, sid, deadline, refinement=0):
        payload = dict(self._invoke('evaluate',list(x),sid,refinement))
        return Endpoint(payload['lower'], payload['upper'], payload['feasible'], payload['provenance'],
                        payload['precision'], dict(payload['metadata']))

    def select_cover(self, records, mandatory, candidates, deadline, config):
        remaining = max(0.0, deadline - self.callbacks['clock']())
        payload = dict(self._invoke('cover',records,list(mandatory),list(candidates),remaining))
        return CoverResult(payload['status'], tuple(payload['selected']), payload['optimal'], dict(payload['metadata']))


def create(description, callbacks, mandatory):
    adapter = NativeAdapter(description, callbacks)
    config = Config('min', description['row_budget'], description['K'], description['epsilon_pool'],
                    description['tau_num'], description['variable_budget'],
                    lower_target=int(description['lower_target']))
    return Controller(adapter, config, mandatory=mandatory, clock=callbacks['clock'])


def episode(controller, ids, version, ranking_x, deadline, incoming, initial_active=None):
    controller.adapter.add_scenarios(ids)
    outcome=controller.run_episode(ids, version, None if ranking_x is None else tuple(ranking_x), deadline,
                                  incoming_violations=dict(incoming),initial_active=initial_active)
    outcome["master_budget_state"]=controller.adapter.master_budget_state()
    return outcome


def band_records(controller):
    return deepcopy(controller.band_events)
