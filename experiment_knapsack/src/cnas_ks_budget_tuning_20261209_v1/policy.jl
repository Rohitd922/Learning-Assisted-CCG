# Solver-free scientific constants, shared by native configuration and tests.
const CN_POOL_RELATIVE_ACCURACY = 0.01
const CN_GLOBAL_NORMALIZED_ACCURACY = 0.01
const CN_SEARCH_ROUND_LIMIT = 5
const CN_MASTER_RELATIVE_GAP = 0.0125
const CN_MASTER_ABSOLUTE_GAP = 0.0

function cn_accuracy_policy()
    return Dict{String,Any}("schema_version"=>"cnas_ks_budget_tuning_20261209_v1_policy_v1","pool_relative_accuracy"=>0.01,"global_normalized_accuracy"=>0.01,"outer_search_round_limit"=>5,"closing_correction"=>true,"master_relative_gap"=>0.0125,"master_absolute_gap"=>0.0,"native_master_comparison_quality_required"=>true,"require_pool_gap_for_handoff"=>false,"pool_gap_is_diagnostic_only"=>true,"uncertainty_normalization_idempotent"=>true,"automatic_zero_gap_tail"=>false,"lower_target"=>5,"block_cap"=>16,"online_seconds"=>600,"accuracy_master_limit"=>2,"accuracy_refinement_scope"=>"native_relative_gap_quality_only","recovery_limit"=>4,"original_native_delta_mu_checks"=>true,"recovery_fill_to_max"=>false,"master_state_reuse"=>true)
end

function cn_validate_accuracy_policy(record)
    expected=cn_accuracy_policy()
    record isa AbstractDict && Set(keys(record))==Set(keys(expected)) || error("Exact frozen KS V6 accuracy policy required")
    for (key,value) in expected
        actual=record[key]
        valid=value isa Bool ? (actual isa Bool && actual===value) :
            value isa Integer ? (actual isa Integer && !(actual isa Bool) && actual==value) :
            value isa AbstractFloat ? (actual isa Real && !(actual isa Bool) && isfinite(actual) && actual==value) :
            (actual isa String && actual==value)
        valid || error("Frozen KS V6 accuracy policy differs: "*key)
    end
    return expected
end

function cn_native_target_sufficiency(z,mu,epsilon;raw_bound=nothing,bound_status_valid=false)
    all(isfinite,(z,mu,epsilon)) && mu>=0 && epsilon>0 || error("Invalid native target proof inputs")
    delta=max(1e-8,1e-8*max(1.0,abs(z)))
    attained=bound_status_valid && raw_bound!==nothing && isfinite(raw_bound)
    raw_gap=attained ? z-raw_bound : nothing
    proxy=max(CN_MASTER_ABSOLUTE_GAP,nextfloat(CN_MASTER_RELATIVE_GAP*abs(z)))
    conservative=nothing
    if attained
        conservative=setprecision(BigFloat,4096) do
            exact=BigFloat(z)-BigFloat(raw_bound)+BigFloat(delta)+BigFloat(mu)
            rounded=Float64(exact)
            BigFloat(rounded)<exact ? nextfloat(rounded) : rounded
        end
    end
    return Dict{String,Any}("delta"=>delta,"mu"=>mu,"epsilon_pool"=>epsilon,
        "configured_relative_gap"=>CN_MASTER_RELATIVE_GAP,"configured_absolute_gap"=>CN_MASTER_ABSOLUTE_GAP,
        "configured_raw_absolute_proxy"=>proxy,"configured_pool_certificate_promised"=>false,
        "raw_bound_status_valid"=>bound_status_valid,"actual_raw_absolute_gap"=>raw_gap,
        "actual_outward_raw_gap_plus_delta_mu"=>conservative,
        "actual_sufficient_if_full_archive_audit_passes"=>attained && conservative<=epsilon,
        "meaning"=>"Configured relative/absolute OR stop does not promise finite-pool epsilon. TIME_LIMIT is no gap guarantee. Only attained raw gap plus unchanged delta/mu is a sufficient diagnostic; actual archive gap is recorded separately.")
end

function cn_budget_policy(arm::AbstractString="A")
    policies=Dict{String,Any}("A"=>Dict{String,Any}("schema_version"=>"cnas_KS_actual_master_budget_v1","arm"=>"A","outer_search_round_limit"=>5,"total_master_budget"=>8,"inner_master_budget"=>3,"routine_admission_limit"=>3,"closing_master_reserve"=>1),"B"=>Dict{String,Any}("schema_version"=>"cnas_KS_actual_master_budget_v1","arm"=>"B","outer_search_round_limit"=>5,"total_master_budget"=>8,"inner_master_budget"=>3,"routine_admission_limit"=>1,"closing_master_reserve"=>1),"C"=>Dict{String,Any}("schema_version"=>"cnas_KS_actual_master_budget_v1","arm"=>"C","outer_search_round_limit"=>5,"total_master_budget"=>5,"inner_master_budget"=>3,"routine_admission_limit"=>1,"closing_master_reserve"=>1))
    haskey(policies,arm)||error("Unregistered A/B/C budget arm")
    return deepcopy(policies[arm])
end
function cn_validate_budget_policy(record)
    record isa AbstractDict&&get(record,"arm",nothing) isa String||error("Explicit A/B/C budget required")
    expected=cn_budget_policy(record["arm"])
    Set(keys(record))==Set(keys(expected))||error("Budget policy keys differ")
    for (key,value) in expected
        actual=record[key]
        valid=value isa Integer ? (actual isa Integer&&!(actual isa Bool)&&actual==value) : (actual isa String&&actual==value)
        valid||error("Frozen actual-master budget differs: "*key)
    end
    return expected
end
