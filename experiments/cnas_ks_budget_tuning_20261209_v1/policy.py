"""Reported KS numerical policy and fresh public-protocol validation."""
from copy import deepcopy
from fractions import Fraction
import math
from pathlib import Path
from experiments.cnas_repaired_20261205_v3.contract import ks_global_gap as _original_gap

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent

POLICY = {'schema_version': 'cnas_ks_budget_tuning_20261209_v1_policy_v1', 'pool_relative_accuracy': 0.01, 'global_normalized_accuracy': 0.01, 'outer_search_round_limit': 5, 'closing_correction': True, 'master_relative_gap': 0.0125, 'master_absolute_gap': 0.0, 'native_master_comparison_quality_required': True, 'require_pool_gap_for_handoff': False, 'pool_gap_is_diagnostic_only': True, 'uncertainty_normalization_idempotent': True, 'automatic_zero_gap_tail': False, 'lower_target': 5, 'block_cap': 16, 'online_seconds': 600, 'accuracy_master_limit': 2, 'accuracy_refinement_scope': 'native_relative_gap_quality_only', 'recovery_limit': 4, 'original_native_delta_mu_checks': True, 'recovery_fill_to_max': False, 'master_state_reuse': True}


def policy_record():
    return deepcopy(POLICY)


def validate_policy(record):
    if not isinstance(record, dict) or set(record) != set(POLICY):
        raise ValueError("Exact frozen KS V6 accuracy policy is required")
    for key, expected in POLICY.items():
        value = record[key]
        if isinstance(expected, bool):
            valid = type(value) is bool and value is expected
        elif isinstance(expected, int):
            valid = type(value) is int and value == expected
        elif isinstance(expected, float):
            valid = type(value) in (int, float) and math.isfinite(value) and value == expected
        else:
            valid = type(value) is type(expected) and value == expected
        if not valid:
            raise ValueError("Frozen KS V6 accuracy policy differs: " + key)
    return policy_record()


def epsilon_pool(reference_scale):
    if (type(reference_scale) not in (int, float) or not math.isfinite(reference_scale)
            or reference_scale < 1):
        raise ValueError("Original finite reference scale must be at least one")
    return POLICY["pool_relative_accuracy"] * reference_scale


def native_gap_target(epsilon):
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Positive finite pool accuracy required")
    return dict(relative=POLICY['master_relative_gap'], absolute=POLICY['master_absolute_gap'],
                automatic_zero_gap_tail=False)


def native_target_sufficiency(z, mu, epsilon, *, raw_bound=None, bound_status_valid=False):
    """Diagnostic only; configured relative stopping promises no pool certificate."""
    if not all(type(v) in (int, float) and math.isfinite(v) for v in (z, mu, epsilon)) or mu < 0:
        raise ValueError("Finite native level, nonnegative pad and positive accuracy required")
    target = native_gap_target(epsilon)
    delta = max(1e-8, 1e-8 * max(1.0, abs(z)))
    attained=bool(bound_status_valid and type(raw_bound) in (int,float) and math.isfinite(raw_bound))
    raw_gap=z-raw_bound if attained else None
    proxy=max(target['absolute'],math.nextafter(target['relative']*abs(z),math.inf))
    conservative=None
    if attained:
        exact=Fraction(z)-Fraction(raw_bound)+Fraction(delta)+Fraction(mu)
        conservative=float(exact)
        if Fraction(conservative)<exact:conservative=math.nextafter(conservative,math.inf)
    return dict(delta=delta,mu=mu,epsilon_pool=epsilon,configured_relative_gap=target['relative'],
        configured_absolute_gap=target['absolute'],configured_raw_absolute_proxy=proxy,
        configured_pool_certificate_promised=False,raw_bound_status_valid=bool(bound_status_valid),
        actual_raw_absolute_gap=raw_gap,actual_outward_raw_gap_plus_delta_mu=conservative,
        actual_sufficient_if_full_archive_audit_passes=bool(attained and conservative<=epsilon),
        meaning='Configured relative/absolute OR stop does not promise finite-pool epsilon. TIME_LIMIT is no gap guarantee. Only attained raw gap plus unchanged delta/mu is a sufficient diagnostic; actual archive gap is recorded separately.')


def handoff_diagnostics(gap,epsilon,mu,*,complete=False,audit_pass=False,eligible=False):
    met=bool(type(gap) in (int,float) and math.isfinite(gap) and -mu<=gap<=epsilon)
    audited=complete is True and audit_pass is True and eligible is True
    return dict(pool_gap_required_for_handoff=False,pool_gap_met=met,pool_gap_certified=met and audited,
        handoff_certification=('finite_pool_epsilon_certified' if met else 'full_archive_level_audited_pool_gap_uncertified')
            if audited else 'not_an_accepted_handoff')


def master_quality_adequate(status,actual_relative_gap):
    """Exact paper helper: nativeOPTIMAL OR attained relative gap<=.0125."""
    return status=='OPTIMAL' or (type(actual_relative_gap) in (int,float)
        and math.isfinite(actual_relative_gap) and actual_relative_gap<=POLICY['master_relative_gap'])


def ks_global_gap(lower, upper, *, robust_feasible, decision_id, provenance,
                  invariant_failure=False, target=0.01):
    if type(target) not in (int, float) or target != POLICY["global_normalized_accuracy"]:
        raise ValueError("The registered V6 full-domain gap target is exactly 0.01")
    return _original_gap(lower, upper, robust_feasible=robust_feasible,
                         decision_id=decision_id, provenance=provenance,
                         invariant_failure=invariant_failure, target=target)


BUDGET_ARMS = {'A': {'schema_version': 'cnas_KS_actual_master_budget_v1', 'arm': 'A', 'outer_search_round_limit': 5, 'total_master_budget': 8, 'inner_master_budget': 3, 'routine_admission_limit': 3, 'closing_master_reserve': 1}, 'B': {'schema_version': 'cnas_KS_actual_master_budget_v1', 'arm': 'B', 'outer_search_round_limit': 5, 'total_master_budget': 8, 'inner_master_budget': 3, 'routine_admission_limit': 1, 'closing_master_reserve': 1}, 'C': {'schema_version': 'cnas_KS_actual_master_budget_v1', 'arm': 'C', 'outer_search_round_limit': 5, 'total_master_budget': 5, 'inner_master_budget': 3, 'routine_admission_limit': 1, 'closing_master_reserve': 1}}


def budget_policy_record(arm='A'):
    if type(arm) is not str or arm not in BUDGET_ARMS:raise ValueError('Unregistered budget arm')
    return deepcopy(BUDGET_ARMS[arm])


def validate_budget_policy(record):
    if type(record) is not dict or record.get('arm') not in BUDGET_ARMS:raise ValueError('Explicit A/B/C budget policy required')
    expected=BUDGET_ARMS[record['arm']]
    if set(record)!=set(expected) or any(type(record[k]) is not type(v) or record[k]!=v for k,v in expected.items()):
        raise ValueError('Exact registered A/B/C actual-master budget differs')
    return deepcopy(expected)


def production_sources():
    from reproduce.native import source_files
    return tuple(ROOT / name for name in source_files(ROOT, "ks"))


def source_hashes():
    from reproduce.native import sha
    return {path.relative_to(ROOT).as_posix(): sha(path) for path in production_sources()}


def validate_protocol_policy(protocol):
    from reproduce.native import validate_protocol
    validate_protocol(protocol, "ks", root=ROOT)
    return policy_record()


def verify_frozen(protocol):
    """Validate a fresh public protocol; historical campaign authorities are external."""
    validate_protocol_policy(protocol)
    return True
