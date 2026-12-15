# filename: mlaccCCGlang_terminal_audit_for_bnp.jl
#
# Lagrangian ML-accelerated CCG benchmark for BnP instances with:
# - master phase 1 and phase 2 kept unchanged (from src/ccg_lagrangian.jl)
# - adversarial oracle replaced by NN-MILP budget uncertainty solve

using Gurobi
using JSON
using Dates
using PyCall
using JuMP
import MathOptInterface as MOI
using Random
using DataFrames
using CSV
using DataStructures
using DataStructures: OrderedDict
using ONNXRunTime
using BSON
using LinearAlgebra
using DecisionTree
using Statistics
using SHA
import ONNXRunTime as ORT

@pyimport joblib

working_dir = normpath(joinpath(@__DIR__, "..", "..", ".."))

################
########## include functions from the src folder ##########################
include(joinpath(working_dir, "src", "helper.jl"))
include(joinpath(working_dir, "src", "ro_functions.jl"))
include(joinpath(working_dir, "src", "ccg.jl"))
include(joinpath(working_dir, "src", "ccg_lagrangian.jl"))
include(joinpath(working_dir, "src", "exact_master_aro.jl"))

## include NN-MILP embed utilities
include(joinpath(working_dir, "scripts", "second_stage_deepset", "embed_pytorch_to_jump.jl"))
include(
    joinpath(
        working_dir,
        "scripts",
        "aro",
        "gap_reduction_v5",
        "adversarial_ap_lp_ascent_deepset_gapred.jl",
    ),
)
include(
    joinpath(
        working_dir,
        "scripts",
        "aro",
        "gap_reduction_v5",
        "candidate_portfolio_oracle.jl",
    ),
)
############################################################################################

############################### run configuration ##########################################
lambda_multiplier_list = [1.5, 500.0]
warm_start_num = 5
seed = 1
resume_existing = true
continue_on_instance_error = true

## NN-MILP settings
master_solver = "ml_lagrangian"
second_stage_solver = "nn_mip"
deepset_mip_time_limit_sec = 200.0
deepset_mip_retry_on_no_solution = false
deepset_mip_retry_time_limit_sec = 400.0
deepset_mip_retry_mip_focus = 1
deepset_mip_retry_heuristics = 0.5
deepset_mip_retry_start_node_limit = -1
deepset_mip_retry_norel_heur_time_sec = 0.0
deepset_mip_relative_gap = -1.0
deepset_mip_absolute_gap = -1.0
lp_ascent_num_restarts = 200
lp_ascent_max_iter = 600
lp_ascent_tol_improve = 1e-8
lp_ascent_step_tol = 1e-12
lp_ascent_seed = 20260312
lp_ascent_step_sizes = [1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005]
lp_ascent_use_master_starts = true
lp_ascent_master_start_limit = 32
lp_ascent_cache_by_decision = false
lp_ascent_seed_stride = 1009
lp_portfolio_enabled = false
lp_portfolio_exact_eval_limit = 10
lp_portfolio_predicted_top_k = 6
lp_portfolio_diverse_k = 2
lp_portfolio_history_k = 2
lp_portfolio_diversity_threshold = 0.10
lp_portfolio_cuts_per_iteration = 3
lp_portfolio_dedup_digits = 8
lp_rescue_enabled = false
lp_rescue_max_uses = 1
lp_rescue_exact_eval_limit = 108
lp_rescue_predicted_top_k = 100
lp_rescue_diverse_k = 0
lp_rescue_history_k = 8
lp_rescue_cuts_per_use = 1
lp_rescue_min_remaining_sec = 60.0
lp_rescue_followup_stagnation_enabled = false
lp_rescue_followup_max_iterations = 10
lp_terminal_audit_enabled = false
lp_terminal_audit_exact_eval_limit = 108
lp_terminal_audit_predicted_top_k = 100
lp_terminal_audit_diverse_k = 0
lp_terminal_audit_history_k = 8
lp_terminal_audit_top_candidate_limit = 10
deepset_experiment_dir_override = ""  # strict wrappers must provide this explicitly
instance_time_limit_sec = 600.0
expected_instance_count = 0
max_ccg_iterations = 100
heuristic_gap_tolerance = 1e-5
stagnation_patience = 3
stagnation_min_elapsed_sec = 60.0
stagnation_abs_improvement = 1e-5
stagnation_rel_improvement = 1e-3
max_normalized_extrapolation = 0.10
############################################################################################

function parse_bool_env(var_name::String, default::Bool)
    if !haskey(ENV, var_name)
        return default
    end
    raw = lowercase(strip(ENV[var_name]))
    return raw in ("1", "true", "yes", "y")
end

function parse_float_env(var_name::String, default::Float64)
    if !haskey(ENV, var_name)
        return default
    end
    raw = strip(ENV[var_name])
    try
        return parse(Float64, raw)
    catch
        error("Invalid float value for $(var_name): $(raw)")
    end
end

function parse_int_env(var_name::String, default::Int)
    if !haskey(ENV, var_name)
        return default
    end
    raw = strip(ENV[var_name])
    try
        return parse(Int, raw)
    catch
        error("Invalid integer value for $(var_name): $(raw)")
    end
end

function parse_float_csv_env(var_name::String, default::Vector{Float64})
    if !haskey(ENV, var_name)
        return default
    end
    values = Float64[]
    for token in split(ENV[var_name], ",")
        raw = strip(token)
        isempty(raw) && continue
        push!(values, parse(Float64, raw))
    end
    isempty(values) && error("$(var_name) must contain at least one float value.")
    return values
end

function parse_int_csv_env(var_name::String, default::Vector{Int})
    if !haskey(ENV, var_name)
        return default
    end
    values = Int[]
    for token in split(ENV[var_name], ",")
        raw = strip(token)
        isempty(raw) && continue
        push!(values, parse(Int, raw))
    end
    isempty(values) && error("$(var_name) must contain at least one integer value.")
    return values
end

function parse_int_float_map_env(var_name::String)
    values = Dict{Int, Float64}()
    if !haskey(ENV, var_name) || isempty(strip(ENV[var_name]))
        return values
    end
    for token in split(ENV[var_name], ",")
        raw = strip(token)
        isempty(raw) && continue
        sep = occursin(":", raw) ? ":" : (occursin("=", raw) ? "=" : "")
        isempty(sep) &&
            error("$(var_name) entries must use size:seconds or size=seconds; got '$(raw)'.")
        pieces = split(raw, sep; limit = 2)
        length(pieces) == 2 ||
            error("$(var_name) entries must use size:seconds or size=seconds; got '$(raw)'.")
        size = parse(Int, strip(pieces[1]))
        limit_sec = parse(Float64, strip(pieces[2]))
        size > 0 || error("$(var_name) size must be > 0; got $(size).")
        limit_sec > 0 || error("$(var_name) limit must be > 0; got $(limit_sec).")
        values[size] = limit_sec
    end
    isempty(values) && error("$(var_name) was supplied but no entries were parsed.")
    return values
end

function format_time_limit_map(limits::Dict{Int, Float64})
    return join(["$(sz):$(limits[sz])" for sz in sort(collect(keys(limits)))], ",")
end

function ordered_time_limit_map(limits::Dict{Int, Float64})
    return OrderedDict(string(sz) => limits[sz] for sz in sort(collect(keys(limits))))
end

function build_instance_time_limit_by_size(
    instance_sizes::Vector{Int},
    default_limit_sec::Float64,
)
    multiplier_supplied =
        haskey(ENV, "MIPAP_INSTANCE_TIME_LIMIT_SIZE_MULTIPLIER_SEC") &&
        !isempty(strip(ENV["MIPAP_INSTANCE_TIME_LIMIT_SIZE_MULTIPLIER_SEC"]))
    map_supplied =
        haskey(ENV, "MIPAP_INSTANCE_TIME_LIMIT_BY_SIZE_SEC") &&
        !isempty(strip(ENV["MIPAP_INSTANCE_TIME_LIMIT_BY_SIZE_SEC"]))

    limits = Dict{Int, Float64}()
    if multiplier_supplied
        multiplier_sec = parse(Float64, strip(ENV["MIPAP_INSTANCE_TIME_LIMIT_SIZE_MULTIPLIER_SEC"]))
        multiplier_sec > 0 ||
            error("MIPAP_INSTANCE_TIME_LIMIT_SIZE_MULTIPLIER_SEC must be > 0.")
        for size in instance_sizes
            limits[size] = Float64(size) * multiplier_sec
        end
    end

    explicit_limits = parse_int_float_map_env("MIPAP_INSTANCE_TIME_LIMIT_BY_SIZE_SEC")
    for (size, limit_sec) in explicit_limits
        limits[size] = limit_sec
    end

    if map_supplied && !multiplier_supplied
        missing_sizes = [size for size in instance_sizes if !haskey(limits, size)]
        isempty(missing_sizes) ||
            error(
                "MIPAP_INSTANCE_TIME_LIMIT_BY_SIZE_SEC must include every requested " *
                "MIPAP_INSTANCE_SIZES entry; missing $(missing_sizes).",
            )
    end

    for size in instance_sizes
        if !haskey(limits, size)
            limits[size] = default_limit_sec
        end
    end
    return limits
end

function resolve_project_path(raw_path::AbstractString, default_path::AbstractString)
    path = strip(String(raw_path))
    if isempty(path)
        return default_path
    end
    return isabspath(path) ? path : joinpath(working_dir, path)
end

master_solver =
    lowercase(String(strip(get(ENV, "MIPAP_MASTER_SOLVER", master_solver))))
second_stage_solver =
    lowercase(String(strip(get(ENV, "MIPAP_SECOND_STAGE_SOLVER", second_stage_solver))))
resume_existing = parse_bool_env("MIPAP_RESUME_EXISTING", resume_existing)
continue_on_instance_error = parse_bool_env("MIPAP_CONTINUE_ON_INSTANCE_ERROR", continue_on_instance_error)
warm_start_num = parse_int_env("MIPAP_WARM_START_NUM", parse_int_env("WARM_START_NUM", warm_start_num))
deepset_mip_time_limit_sec = parse_float_env("MIPAP_DEEPSET_MIP_TIME_LIMIT_SEC", deepset_mip_time_limit_sec)
deepset_mip_retry_on_no_solution =
    parse_bool_env("MIPAP_RETRY_NNMILP_ON_NO_SOLUTION", deepset_mip_retry_on_no_solution)
deepset_mip_retry_time_limit_sec =
    parse_float_env("MIPAP_RETRY_NNMILP_TIME_LIMIT_SEC", max(2.0 * deepset_mip_time_limit_sec, deepset_mip_retry_time_limit_sec))
deepset_mip_retry_mip_focus =
    parse_int_env("MIPAP_RETRY_NNMILP_MIP_FOCUS", deepset_mip_retry_mip_focus)
deepset_mip_retry_heuristics =
    parse_float_env("MIPAP_RETRY_NNMILP_HEURISTICS", deepset_mip_retry_heuristics)
deepset_mip_retry_start_node_limit =
    parse_int_env("MIPAP_RETRY_NNMILP_START_NODE_LIMIT", deepset_mip_retry_start_node_limit)
deepset_mip_retry_norel_heur_time_sec =
    parse_float_env("MIPAP_RETRY_NNMILP_NOREL_HEUR_TIME_SEC", deepset_mip_retry_norel_heur_time_sec)
deepset_mip_relative_gap =
    parse_float_env("MIPAP_DEEPSET_MIP_REL_GAP", deepset_mip_relative_gap)
deepset_mip_absolute_gap =
    parse_float_env("MIPAP_DEEPSET_MIP_ABS_GAP", deepset_mip_absolute_gap)
lp_ascent_num_restarts =
    parse_int_env("MIPAP_LP_ASCENT_NUM_RESTARTS", lp_ascent_num_restarts)
lp_ascent_max_iter =
    parse_int_env("MIPAP_LP_ASCENT_MAX_ITER", lp_ascent_max_iter)
lp_ascent_tol_improve =
    parse_float_env("MIPAP_LP_ASCENT_TOL_IMPROVE", lp_ascent_tol_improve)
lp_ascent_step_tol =
    parse_float_env("MIPAP_LP_ASCENT_STEP_TOL", lp_ascent_step_tol)
lp_ascent_seed =
    parse_int_env("MIPAP_LP_ASCENT_SEED", lp_ascent_seed)
lp_ascent_step_sizes =
    parse_float_csv_env("MIPAP_LP_ASCENT_STEP_SIZES", lp_ascent_step_sizes)
lp_ascent_use_master_starts =
    parse_bool_env("MIPAP_LP_ASCENT_USE_MASTER_STARTS", lp_ascent_use_master_starts)
lp_ascent_master_start_limit =
    parse_int_env("MIPAP_LP_ASCENT_MASTER_START_LIMIT", lp_ascent_master_start_limit)
lp_ascent_cache_by_decision =
    parse_bool_env("MIPAP_LP_ASCENT_CACHE_BY_DECISION", lp_ascent_cache_by_decision)
lp_ascent_seed_stride =
    parse_int_env("MIPAP_LP_ASCENT_SEED_STRIDE", lp_ascent_seed_stride)
lp_portfolio_enabled =
    parse_bool_env("MIPAP_LP_PORTFOLIO_ENABLED", lp_portfolio_enabled)
lp_portfolio_exact_eval_limit =
    parse_int_env("MIPAP_LP_PORTFOLIO_EXACT_EVAL_LIMIT", lp_portfolio_exact_eval_limit)
lp_portfolio_predicted_top_k =
    parse_int_env("MIPAP_LP_PORTFOLIO_PREDICTED_TOP_K", lp_portfolio_predicted_top_k)
lp_portfolio_diverse_k =
    parse_int_env("MIPAP_LP_PORTFOLIO_DIVERSE_K", lp_portfolio_diverse_k)
lp_portfolio_history_k =
    parse_int_env("MIPAP_LP_PORTFOLIO_HISTORY_K", lp_portfolio_history_k)
lp_portfolio_diversity_threshold =
    parse_float_env("MIPAP_LP_PORTFOLIO_DIVERSITY_THRESHOLD", lp_portfolio_diversity_threshold)
lp_portfolio_cuts_per_iteration =
    parse_int_env("MIPAP_LP_PORTFOLIO_CUTS_PER_ITERATION", lp_portfolio_cuts_per_iteration)
lp_portfolio_dedup_digits =
    parse_int_env("MIPAP_LP_PORTFOLIO_DEDUP_DIGITS", lp_portfolio_dedup_digits)
lp_rescue_enabled =
    parse_bool_env("MIPAP_LP_RESCUE_ENABLED", lp_rescue_enabled)
lp_rescue_max_uses =
    parse_int_env("MIPAP_LP_RESCUE_MAX_USES", lp_rescue_max_uses)
lp_rescue_exact_eval_limit =
    parse_int_env("MIPAP_LP_RESCUE_EXACT_EVAL_LIMIT", lp_rescue_exact_eval_limit)
lp_rescue_predicted_top_k =
    parse_int_env("MIPAP_LP_RESCUE_PREDICTED_TOP_K", lp_rescue_predicted_top_k)
lp_rescue_diverse_k =
    parse_int_env("MIPAP_LP_RESCUE_DIVERSE_K", lp_rescue_diverse_k)
lp_rescue_history_k =
    parse_int_env("MIPAP_LP_RESCUE_HISTORY_K", lp_rescue_history_k)
lp_rescue_cuts_per_use =
    parse_int_env("MIPAP_LP_RESCUE_CUTS_PER_USE", lp_rescue_cuts_per_use)
lp_rescue_min_remaining_sec =
    parse_float_env("MIPAP_LP_RESCUE_MIN_REMAINING_SEC", lp_rescue_min_remaining_sec)
lp_rescue_followup_stagnation_enabled = parse_bool_env(
    "MIPAP_LP_RESCUE_FOLLOWUP_STAGNATION_ENABLED",
    lp_rescue_followup_stagnation_enabled,
)
lp_rescue_followup_max_iterations = parse_int_env(
    "MIPAP_LP_RESCUE_FOLLOWUP_MAX_ITERATIONS",
    lp_rescue_followup_max_iterations,
)
lp_terminal_audit_enabled =
    parse_bool_env("MIPAP_LP_TERMINAL_AUDIT_ENABLED", lp_terminal_audit_enabled)
lp_terminal_audit_exact_eval_limit = parse_int_env(
    "MIPAP_LP_TERMINAL_AUDIT_EXACT_EVAL_LIMIT",
    lp_terminal_audit_exact_eval_limit,
)
lp_terminal_audit_predicted_top_k = parse_int_env(
    "MIPAP_LP_TERMINAL_AUDIT_PREDICTED_TOP_K",
    lp_terminal_audit_predicted_top_k,
)
lp_terminal_audit_diverse_k = parse_int_env(
    "MIPAP_LP_TERMINAL_AUDIT_DIVERSE_K",
    lp_terminal_audit_diverse_k,
)
lp_terminal_audit_history_k = parse_int_env(
    "MIPAP_LP_TERMINAL_AUDIT_HISTORY_K",
    lp_terminal_audit_history_k,
)
lp_terminal_audit_top_candidate_limit = parse_int_env(
    "MIPAP_LP_TERMINAL_AUDIT_TOP_CANDIDATE_LIMIT",
    lp_terminal_audit_top_candidate_limit,
)
deepset_allow_requires_new_milp_hardcode =
    parse_bool_env("MIPAP_ALLOW_REQUIRES_NEW_MILP_HARDCODE", false)
deepset_experiment_group = String(strip(get(ENV, "MIPAP_DEEPSET_EXPERIMENT_GROUP", "deepset_all_sizes_consistent")))
deepset_experiment_dir_override =
    String(strip(get(ENV, "MIPAP_DEEPSET_EXPERIMENT_DIR_OVERRIDE", deepset_experiment_dir_override)))
strict_consistent_model_data = parse_bool_env("MIPAP_STRICT_CONSISTENT_MODEL_DATA", true)
use_consistent_warm_start = parse_bool_env("MIPAP_USE_CONSISTENT_WARM_START", true)
strict_consistent_warm_start = parse_bool_env("MIPAP_STRICT_CONSISTENT_WARM_START", true)
consistent_warm_start_pool_limit = parse(Int, strip(get(ENV, "MIPAP_CONSISTENT_WARM_POOL_LIMIT", "5000")))
consistent_warm_data_root = String(strip(
    get(
        ENV,
        "MIPAP_CONSISTENT_WARM_DATA_ROOT",
        joinpath(working_dir, "data", "training_consistent"),
    ),
))
instance_time_limit_sec = parse_float_env("MIPAP_INSTANCE_TIME_LIMIT_SEC", instance_time_limit_sec)
expected_instance_count =
    parse_int_env("MIPAP_EXPECTED_INSTANCE_COUNT", expected_instance_count)
max_ccg_iterations = parse_int_env("MIPAP_MAX_CCG_ITERATIONS", max_ccg_iterations)
heuristic_gap_tolerance = parse_float_env("MIPAP_HEURISTIC_GAP_TOL", heuristic_gap_tolerance)
stagnation_patience = parse_int_env("MIPAP_STAGNATION_PATIENCE", stagnation_patience)
stagnation_min_elapsed_sec =
    parse_float_env("MIPAP_STAGNATION_MIN_ELAPSED_SEC", stagnation_min_elapsed_sec)
stagnation_abs_improvement =
    parse_float_env("MIPAP_STAGNATION_ABS_IMPROVEMENT", stagnation_abs_improvement)
stagnation_rel_improvement =
    parse_float_env("MIPAP_STAGNATION_REL_IMPROVEMENT", stagnation_rel_improvement)
max_normalized_extrapolation =
    parse_float_env("MIPAP_MAX_NORMALIZED_EXTRAPOLATION", max_normalized_extrapolation)
run_tag_override = String(strip(get(ENV, "MIPAP_RUN_TAG", "")))
instance_limit = parse_int_env("MIPAP_INSTANCE_LIMIT", 0)
preflight_only = parse_bool_env("MIPAP_PREFLIGHT_ONLY", false)
results_path_override = String(strip(get(ENV, "MIPAP_RESULTS_PATH", "")))
instances_path_override = String(strip(get(ENV, "MIPAP_INSTANCES_PATH", "")))
lambda_models_dir_override = String(strip(get(ENV, "MIPAP_LAMBDA_MODELS_DIR", "")))
score_models_root_override = String(strip(get(ENV, "MIPAP_SCORE_MODELS_ROOT", "")))
benchmark_uncertainty_root_override = String(strip(get(ENV, "MIPAP_BENCHMARK_UNCERTAINTY_ROOT", "")))

isempty(deepset_experiment_dir_override) &&
    error("MIPAP_DEEPSET_EXPERIMENT_DIR_OVERRIDE is required; no latest/legacy DeepSet fallback is allowed.")
if master_solver == "ml_lagrangian"
    isempty(lambda_models_dir_override) &&
        error("MIPAP_LAMBDA_MODELS_DIR is required; no active/legacy lambda fallback is allowed.")
    isempty(score_models_root_override) &&
        error("MIPAP_SCORE_MODELS_ROOT is required; no active/legacy scoring fallback is allowed.")
elseif master_solver == "exact"
    !isempty(lambda_models_dir_override) &&
        error("Exact-master mode must not set MIPAP_LAMBDA_MODELS_DIR; master ML is disabled.")
    !isempty(score_models_root_override) &&
        error("Exact-master mode must not set MIPAP_SCORE_MODELS_ROOT; master scoring NN is disabled.")
else
    error("MIPAP_MASTER_SOLVER must be 'ml_lagrangian' or 'exact'.")
end

instance_time_limit_sec > 0 || error("MIPAP_INSTANCE_TIME_LIMIT_SEC must be > 0.")
expected_instance_count >= 0 || error("MIPAP_EXPECTED_INSTANCE_COUNT must be >= 0.")
max_ccg_iterations > 0 || error("MIPAP_MAX_CCG_ITERATIONS must be > 0.")
warm_start_num > 0 || error("MIPAP_WARM_START_NUM must be > 0.")
second_stage_solver in ("nn_mip", "lp_ascent") ||
    error("MIPAP_SECOND_STAGE_SOLVER must be 'nn_mip' or 'lp_ascent'.")
0 <= deepset_mip_retry_mip_focus <= 3 ||
    error("MIPAP_RETRY_NNMILP_MIP_FOCUS must be an integer in 0:3.")
0.0 <= deepset_mip_retry_heuristics <= 1.0 ||
    error("MIPAP_RETRY_NNMILP_HEURISTICS must be in [0, 1].")
deepset_mip_retry_start_node_limit >= -1 ||
    error("MIPAP_RETRY_NNMILP_START_NODE_LIMIT must be >= -1.")
deepset_mip_retry_norel_heur_time_sec >= 0.0 ||
    error("MIPAP_RETRY_NNMILP_NOREL_HEUR_TIME_SEC must be >= 0.")
lp_ascent_num_restarts > 0 || error("MIPAP_LP_ASCENT_NUM_RESTARTS must be > 0.")
lp_ascent_max_iter > 0 || error("MIPAP_LP_ASCENT_MAX_ITER must be > 0.")
lp_ascent_tol_improve >= 0.0 || error("MIPAP_LP_ASCENT_TOL_IMPROVE must be >= 0.")
lp_ascent_step_tol >= 0.0 || error("MIPAP_LP_ASCENT_STEP_TOL must be >= 0.")
all(alpha -> 0.0 < alpha <= 1.0, lp_ascent_step_sizes) ||
    error("MIPAP_LP_ASCENT_STEP_SIZES must contain values in (0, 1].")
lp_ascent_master_start_limit >= 0 ||
    error("MIPAP_LP_ASCENT_MASTER_START_LIMIT must be >= 0.")
lp_ascent_seed_stride > 0 || error("MIPAP_LP_ASCENT_SEED_STRIDE must be > 0.")
lp_portfolio_exact_eval_limit > 0 ||
    error("MIPAP_LP_PORTFOLIO_EXACT_EVAL_LIMIT must be > 0.")
lp_portfolio_predicted_top_k >= 0 ||
    error("MIPAP_LP_PORTFOLIO_PREDICTED_TOP_K must be >= 0.")
lp_portfolio_diverse_k >= 0 || error("MIPAP_LP_PORTFOLIO_DIVERSE_K must be >= 0.")
lp_portfolio_history_k >= 0 || error("MIPAP_LP_PORTFOLIO_HISTORY_K must be >= 0.")
lp_portfolio_diversity_threshold >= 0.0 ||
    error("MIPAP_LP_PORTFOLIO_DIVERSITY_THRESHOLD must be >= 0.")
lp_portfolio_cuts_per_iteration > 0 ||
    error("MIPAP_LP_PORTFOLIO_CUTS_PER_ITERATION must be > 0.")
lp_portfolio_dedup_digits >= 0 || error("MIPAP_LP_PORTFOLIO_DEDUP_DIGITS must be >= 0.")
lp_rescue_max_uses >= 0 || error("MIPAP_LP_RESCUE_MAX_USES must be >= 0.")
lp_rescue_exact_eval_limit >= lp_portfolio_exact_eval_limit ||
    error("MIPAP_LP_RESCUE_EXACT_EVAL_LIMIT must be >= the standard portfolio limit.")
lp_rescue_predicted_top_k >= 0 || error("MIPAP_LP_RESCUE_PREDICTED_TOP_K must be >= 0.")
lp_rescue_diverse_k >= 0 || error("MIPAP_LP_RESCUE_DIVERSE_K must be >= 0.")
lp_rescue_history_k >= 0 || error("MIPAP_LP_RESCUE_HISTORY_K must be >= 0.")
lp_rescue_cuts_per_use > 0 || error("MIPAP_LP_RESCUE_CUTS_PER_USE must be > 0.")
lp_rescue_cuts_per_use <= lp_rescue_exact_eval_limit ||
    error("MIPAP_LP_RESCUE_CUTS_PER_USE cannot exceed the rescue evaluation limit.")
lp_rescue_min_remaining_sec >= 0.0 ||
    error("MIPAP_LP_RESCUE_MIN_REMAINING_SEC must be >= 0.")
lp_rescue_followup_max_iterations > 0 ||
    error("MIPAP_LP_RESCUE_FOLLOWUP_MAX_ITERATIONS must be > 0.")
if lp_rescue_followup_stagnation_enabled && !lp_rescue_enabled
    error("Post-rescue stagnation control requires MIPAP_LP_RESCUE_ENABLED=true.")
end
if lp_rescue_enabled && (!lp_portfolio_enabled || second_stage_solver != "lp_ascent")
    error("MIPAP_LP_RESCUE_ENABLED=true requires the LP-ascent portfolio solver.")
end
lp_terminal_audit_exact_eval_limit >= lp_portfolio_exact_eval_limit ||
    error("MIPAP_LP_TERMINAL_AUDIT_EXACT_EVAL_LIMIT must be >= the standard portfolio limit.")
lp_terminal_audit_predicted_top_k >= 0 ||
    error("MIPAP_LP_TERMINAL_AUDIT_PREDICTED_TOP_K must be >= 0.")
lp_terminal_audit_diverse_k >= 0 ||
    error("MIPAP_LP_TERMINAL_AUDIT_DIVERSE_K must be >= 0.")
lp_terminal_audit_history_k >= 0 ||
    error("MIPAP_LP_TERMINAL_AUDIT_HISTORY_K must be >= 0.")
lp_terminal_audit_top_candidate_limit >= 0 ||
    error("MIPAP_LP_TERMINAL_AUDIT_TOP_CANDIDATE_LIMIT must be >= 0.")
if lp_terminal_audit_enabled && (!lp_portfolio_enabled || second_stage_solver != "lp_ascent")
    error("MIPAP_LP_TERMINAL_AUDIT_ENABLED=true requires the LP-ascent portfolio solver.")
end
if lp_portfolio_enabled && second_stage_solver != "lp_ascent"
    error("MIPAP_LP_PORTFOLIO_ENABLED=true requires MIPAP_SECOND_STAGE_SOLVER=lp_ascent.")
end
heuristic_gap_tolerance >= 0 || error("MIPAP_HEURISTIC_GAP_TOL must be >= 0.")
stagnation_patience > 0 || error("MIPAP_STAGNATION_PATIENCE must be > 0.")
stagnation_min_elapsed_sec >= 0 || error("MIPAP_STAGNATION_MIN_ELAPSED_SEC must be >= 0.")
stagnation_abs_improvement >= 0 || error("MIPAP_STAGNATION_ABS_IMPROVEMENT must be >= 0.")
stagnation_rel_improvement >= 0 || error("MIPAP_STAGNATION_REL_IMPROVEMENT must be >= 0.")
max_normalized_extrapolation >= 0 || error("MIPAP_MAX_NORMALIZED_EXTRAPOLATION must be >= 0.")
instance_limit >= 0 || error("MIPAP_INSTANCE_LIMIT must be >= 0.")
if strict_consistent_model_data && (!use_consistent_warm_start || !strict_consistent_warm_start)
    error(
        "Strict consistent-model mode requires MIPAP_USE_CONSISTENT_WARM_START=true and " *
        "MIPAP_STRICT_CONSISTENT_WARM_START=true.",
    )
end

const RUN_LOG_IO = Ref{Union{Nothing, IO}}(nothing)

function init_run_logger(results_path::String)
    ts = Dates.format(Dates.now(), "yyyymmdd_HHMMSS")
    log_path = joinpath(results_path, "mlaccCCGlang_mipap_for_bnp_$(ts).log")
    RUN_LOG_IO[] = open(log_path, "w")
    return log_path
end

function logmsg(msg::AbstractString)
    ts = Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS")
    line = "[$ts] $msg"
    println(line)
    if RUN_LOG_IO[] !== nothing
        println(RUN_LOG_IO[], line)
        flush(RUN_LOG_IO[])
    end
end

function close_run_logger()
    if RUN_LOG_IO[] !== nothing
        close(RUN_LOG_IO[])
        RUN_LOG_IO[] = nothing
    end
end

function parse_target_lambdas_from_env(default_lambdas::Vector{Float64})
    raw = get(ENV, "MIPAP_TARGET_LAMBDAS", "")
    if isempty(strip(raw))
        return default_lambdas
    end
    parsed = Float64[]
    for token in split(raw, ',')
        value = strip(token)
        isempty(value) && continue
        push!(parsed, parse(Float64, value))
    end
    isempty(parsed) && return default_lambdas
    return parsed
end

function load_target_instance_keys_by_lambda_from_csv(path::String)
    targets = Dict{Float64, Set{String}}()
    if isempty(strip(path))
        return targets, ""
    end

    csv_path = isabspath(path) ? path : joinpath(working_dir, path)
    isfile(csv_path) || error("Target missing-keys CSV not found: $csv_path")

    df = CSV.File(csv_path) |> DataFrame
    colnames = Set(String.(names(df)))
    (("lambda_label" in colnames) && ("instance_key" in colnames)) ||
        error("Target CSV must contain columns: lambda_label, instance_key")

    for row in eachrow(df)
        lambda_label = try
            Float64(row["lambda_label"])
        catch
            parse(Float64, strip(String(row["lambda_label"])))
        end
        instance_key = strip(String(row["instance_key"]))
        isempty(instance_key) && continue
        if !haskey(targets, lambda_label)
            targets[lambda_label] = Set{String}()
        end
        push!(targets[lambda_label], instance_key)
    end

    return targets, csv_path
end

lambda_multiplier_list = parse_target_lambdas_from_env(Float64.(lambda_multiplier_list))

function ensure_online_minmax_scaler_class!()
    # DeepSet scalers were pickled with a custom class defined in Python __main__.
    # Registering the same class name here allows joblib.load to unpickle safely.
    py"""
import __main__
import numpy as np

if not hasattr(__main__, "OnlineMinMaxScaler"):
    class OnlineMinMaxScaler:
        def __init__(self, eps=1e-8):
            self.min_ = None
            self.max_ = None
            self.eps = eps

        def partial_fit(self, x):
            if x.size == 0:
                return
            x_min = np.min(x, axis=0)
            x_max = np.max(x, axis=0)
            if self.min_ is None:
                self.min_ = x_min.copy()
                self.max_ = x_max.copy()
            else:
                self.min_ = np.minimum(self.min_, x_min)
                self.max_ = np.maximum(self.max_, x_max)

        def fit(self, arrays):
            for arr in arrays:
                self.partial_fit(arr)
            return self

        def transform(self, x):
            denom = np.maximum(self.max_ - self.min_, self.eps)
            return ((x - self.min_) / denom).astype(np.float32)

        def inverse_transform(self, x):
            denom = np.maximum(self.max_ - self.min_, self.eps)
            return (x * denom + self.min_).astype(np.float32)

    __main__.OnlineMinMaxScaler = OnlineMinMaxScaler
"""
end

function parse_key_to_tuple(key_str::String)
    try
        return Meta.parse(key_str) |> eval
    catch
        return nothing
    end
end

function load_tuple_key_dict(path::String)
    out = OrderedDict()
    if !isfile(path)
        return out
    end
    raw = JSON.parsefile(path)
    for (k, v) in raw
        kt = parse_key_to_tuple(k)
        if kt !== nothing
            out[kt] = v
        end
    end
    return out
end

function save_json(path::String, data)
    temp_path = path * ".tmp"
    open(temp_path, "w") do io
        JSON.print(io, data)
    end
    mv(temp_path, path; force = true)
end

function required_deepset_files_present(size_dir::String)
    required = [
        "config.json",
        "model_architecture.txt",
        "onnx_io_spec.json",
        "best_model.pth",
        "model.onnx",
        "x_set_scaler.pkl",
        "xi_set_scaler.pkl",
        "output_scaler.pkl",
    ]
    return all(name -> isfile(joinpath(size_dir, name)), required)
end

function complete_deepset_experiment(exp_dir::String, required_sizes::Vector{Int})
    return isdir(exp_dir) && all(
        sz -> required_deepset_files_present(joinpath(exp_dir, "size_$(sz)")),
        required_sizes,
    )
end

function resolve_deepset_experiment_dir(
    root::AbstractString,
    override_dir::AbstractString,
    required_sizes::Vector{Int},
)
    if !isempty(strip(override_dir))
        selected = normpath(String(override_dir))
        complete_deepset_experiment(selected, required_sizes) ||
            error("Explicit DeepSet experiment is incomplete for required sizes $(required_sizes): $selected")
        return selected
    end

    root_s = String(root)
    isdir(root_s) || error("DeepSet experiment group directory not found: $root_s")
    candidates = [
        joinpath(root_s, name) for name in readdir(root_s)
        if isdir(joinpath(root_s, name)) && startswith(name, "exp_date_")
    ]
    sort!(candidates, by = path -> stat(path).mtime, rev = true)
    for candidate in candidates
        if complete_deepset_experiment(candidate, required_sizes)
            return normpath(candidate)
        end
    end
    error("No complete DeepSet experiment for required sizes $(required_sizes) found in $root_s")
end

function sanitize_run_component(raw::AbstractString)
    cleaned = replace(strip(String(raw)), r"[^A-Za-z0-9_.-]+" => "_")
    return isempty(cleaned) ? "run" : cleaned
end

function file_sha256(path::String)
    isfile(path) || error("Cannot hash missing file: $path")
    return bytes2hex(SHA.sha256(read(path)))
end

function canonical_path(path::AbstractString)
    normalized = normpath(abspath(String(path)))
    return Sys.iswindows() ? lowercase(normalized) : normalized
end

function validate_deepset_provenance!(
    cfg,
    size_dir::String,
    expected_size::Int,
    expected_data_root::String;
    strict_consistent_data::Bool,
)
    Int(get(cfg, "instance_size", -1)) == expected_size ||
        error("DeepSet config instance_size mismatch in $size_dir")
    nnp = get(cfg, "nn_params", nothing)
    nnp === nothing && error("DeepSet config missing nn_params in $size_dir")
    Int(get(nnp, "max_items", -1)) == expected_size ||
        error("DeepSet max_items mismatch in $size_dir")
    lowercase(string(get(cfg, "aggregation", ""))) == "sum" ||
        error("DeepSet aggregation must be sum in $size_dir")
    string(get(cfg, "target_column", "")) == "second_stage_obj" ||
        error(
            "Standalone experiment requires DeepSet artifacts trained on second_stage_obj only. " *
            "Found target_column=$(get(cfg, "target_column", "<missing>")) in $size_dir",
        )
    lowercase(string(get(cfg, "split_strategy", ""))) == "group" ||
        error(
            "Standalone experiment requires leakage-safe DeepSet group split. " *
            "Found split_strategy=$(get(cfg, "split_strategy", "<missing>")) in $size_dir",
        )

    selected = get(cfg, "selected_architecture", nothing)
    selected === nothing && error("DeepSet config missing selected_architecture in $size_dir")
    Bool(get(selected, "requires_new_milp_hardcode", true)) &&
        error("DeepSet config requires a new MILP hardcode in $size_dir")

    if strict_consistent_data
        configured_root = string(get(cfg, "data_root", ""))
        canonical_path(configured_root) == canonical_path(expected_data_root) ||
            error(
                "DeepSet data_root does not match the required consistent-data root in $size_dir. " *
                "configured=$(configured_root), required=$(expected_data_root)",
            )

        filter_cfg = get(cfg, "uncertainty_set_filter", nothing)
        filter_cfg === nothing && error("DeepSet config missing uncertainty_set_filter in $size_dir")
        Bool(get(filter_cfg, "enabled", false)) ||
            error("DeepSet uncertainty-set filtering was not enabled in $size_dir")
        Bool(get(filter_cfg, "sum_lte_gamma", false)) ||
            error("DeepSet training did not enforce sum(uncertainty) <= gamma in $size_dir")
        Bool(get(filter_cfg, "require_nonnegative_gamma", false)) ||
            error("DeepSet training did not require nonnegative gamma in $size_dir")
        Float64(get(filter_cfg, "lower_bound", Inf)) <= 0.0 ||
            error("DeepSet training uncertainty lower bound excludes 0 in $size_dir")
        Float64(get(filter_cfg, "upper_bound", -Inf)) >= 1.0 ||
            error("DeepSet training uncertainty upper bound excludes 1 in $size_dir")
    end
end

function category_to_consistent_folder(category::Symbol)
    if category == :UN
        return "uncorrelated"
    elseif category == :WC
        return "weakly_correlated"
    elseif category == :ASC
        return "almost_strongly_correlated"
    elseif category == :SC
        return "strongly_correlated"
    end
    error("Unknown category for consistent warm-start lookup: $category")
end

function validate_consistent_data_root(root::String, required_sizes::Vector{Int})
    isdir(root) || error("Consistent training-data root not found: $root")
    category_folders = [
        "uncorrelated",
        "weakly_correlated",
        "almost_strongly_correlated",
        "strongly_correlated",
    ]
    total_csv_files = 0
    for category_folder in category_folders, sz in required_sizes
        size_root = joinpath(root, category_folder, "size_$(sz)")
        isdir(size_root) || error("Missing consistent training-data size folder: $size_root")
        csv_count = 0
        for (_, _, files) in walkdir(size_root)
            csv_count += count(name -> endswith(lowercase(name), ".csv"), files)
        end
        csv_count > 0 || error("No consistent training CSV files found under: $size_root")
        total_csv_files += csv_count
    end
    logmsg(
        "Validated consistent training-data distribution: categories=$(length(category_folders)), " *
        "sizes=$(required_sizes), csv_files=$(total_csv_files)",
    )
    return total_csv_files
end

function parse_uncertainty_vector(raw)::Vector{Float64}
    if raw isa AbstractVector
        return Float64.(raw)
    end
    s = strip(String(raw))
    isempty(s) && error("Encountered empty uncertainty field while parsing warm-start pool.")
    parsed = try
        JSON.parse(s)
    catch e
        error("Uncertainty field is not valid JSON: $(sprint(showerror, e))")
    end
    parsed isa AbstractVector || error("Uncertainty JSON must be an array.")
    return Float64.(parsed)
end

function load_consistent_warm_start_uncertainties(
    consistent_root::AbstractString,
    instance_size::Int,
    category::Symbol,
    gamma::Float64;
    max_count::Int = 5000,
    gamma_tol::Float64 = 1e-8,
)
    cat_folder = category_to_consistent_folder(category)
    size_root = joinpath(String(consistent_root), cat_folder, "size_$(instance_size)")
    isdir(size_root) || error("Consistent warm-start size root not found: $size_root")

    run_dirs = [joinpath(size_root, d) for d in readdir(size_root) if isdir(joinpath(size_root, d))]
    isempty(run_dirs) && error("No run directories found under consistent warm-start root: $size_root")
    sort!(run_dirs, by = p -> stat(p).mtime, rev = true)
    selected_run = first(run_dirs)

    csv_files = sort([
        joinpath(selected_run, f) for f in readdir(selected_run)
        if endswith(lowercase(f), ".csv") && isfile(joinpath(selected_run, f))
    ])
    isempty(csv_files) && error("No CSV files found in consistent warm-start run: $selected_run")

    pool = Vector{Vector{Float64}}()
    seen = Set{String}()

    for csv_path in csv_files
        rows = CSV.File(csv_path)
        for row in rows
            row_gamma = try
                Float64(row[:gamma_budget])
            catch
                continue
            end
            if !isapprox(row_gamma, gamma; atol = gamma_tol, rtol = 0.0)
                continue
            end

            unc = parse_uncertainty_vector(row[:uncertainty])
            length(unc) == instance_size || continue
            if any(v -> v < -1e-8 || v > 1.0 + 1e-8, unc)
                continue
            end
            if sum(unc) > gamma + 1e-6
                continue
            end

            key = join(round.(unc; digits = 8), ",")
            if !(key in seen)
                push!(seen, key)
                push!(pool, unc)
                if length(pool) >= max_count
                    return pool, selected_run
                end
            end
        end
    end

    isempty(pool) && error(
        "No matching consistent warm-start uncertainties found for " *
        "(size=$(instance_size), category=$(category), gamma=$(gamma)) under $(selected_run).",
    )
    return pool, selected_run
end

function validate_discrete_master_pool!(
    pool,
    instance_size::Int,
    gamma::Float64,
    source_label::String,
)
    isempty(pool) && error("Discrete master uncertainty pool is empty: $source_label")
    for (idx, uncertainty) in enumerate(values(pool))
        length(uncertainty) == instance_size ||
            error(
                "Discrete master scenario $idx from $source_label has length $(length(uncertainty)); " *
                "expected $instance_size.",
            )
        any(v -> !isfinite(v) || v < -1e-8 || v > 1.0 + 1e-8, uncertainty) &&
            error("Discrete master scenario $idx from $source_label violates 0 <= u_i <= 1.")
        sum(uncertainty) <= gamma + 1e-6 ||
            error(
                "Discrete master scenario $idx from $source_label violates sum(u) <= gamma: " *
                "sum=$(sum(uncertainty)), gamma=$gamma.",
            )
    end
    return nothing
end

function load_deepset_artifacts_map(
    instance_sizes::Vector{Int},
    deepset_exp_dir::String;
    allow_requires_new_milp_hardcode::Bool = false,
    expected_data_root::String,
    strict_consistent_data::Bool = true,
)
    ensure_online_minmax_scaler_class!()
    bundle = OrderedDict{Int, Dict{String, Any}}()
    for sz in instance_sizes
        size_dir = joinpath(deepset_exp_dir, "size_$(sz)")
        isdir(size_dir) || error("DeepSet size directory not found: $size_dir")
        required_deepset_files_present(size_dir) ||
            error("DeepSet size directory is missing required production artifacts: $size_dir")

        artifacts = load_training_artifacts(
            size_dir;
            weights_file = "best_model.pth",
            verbose = false,
            allow_requires_new_milp_hardcode = allow_requires_new_milp_hardcode,
        )
        validate_deepset_provenance!(
            artifacts.cfg,
            size_dir,
            sz,
            expected_data_root;
            strict_consistent_data = strict_consistent_data,
        )

        onnx_path = joinpath(size_dir, "model.onnx")
        architecture_path = joinpath(size_dir, "model_architecture.txt")
        onnx_spec_path = joinpath(size_dir, "onnx_io_spec.json")
        x_scaler_path = joinpath(size_dir, "x_set_scaler.pkl")
        xi_scaler_path = joinpath(size_dir, "xi_set_scaler.pkl")
        y_scaler_path = joinpath(size_dir, "output_scaler.pkl")
        onnx_model = ORT.load_inference(onnx_path)
        x_scaler = joblib.load(x_scaler_path)
        xi_scaler = joblib.load(xi_scaler_path)
        y_scaler = joblib.load(y_scaler_path)
        onnx_sha256 = file_sha256(onnx_path)
        onnx_spec = JSON.parsefile(onnx_spec_path)
        expected_onnx_sha256 = lowercase(string(get(onnx_spec, "onnx_sha256", "")))
        expected_onnx_sha256 == onnx_sha256 ||
            error(
                "model.onnx SHA256 does not match onnx_io_spec.json in $size_dir: " *
                "expected=$expected_onnx_sha256, actual=$onnx_sha256",
            )

        length(Array(x_scaler[:min_])) == artifacts.x_in_dim ||
            error("x scaler dimension mismatch in $size_dir")
        length(Array(xi_scaler[:min_])) == artifacts.xi_in_dim ||
            error("xi scaler dimension mismatch in $size_dir")
        length(Array(y_scaler[:min_])) == 1 ||
            error("output scaler must contain exactly one feature in $size_dir")

        bundle[sz] = Dict(
            "size_dir" => size_dir,
            "artifacts" => artifacts,
            "onnx_model" => onnx_model,
            "x_scaler" => x_scaler,
            "xi_scaler" => xi_scaler,
            "y_scaler" => y_scaler,
            "artifact_sha256" => OrderedDict(
                "best_model.pth" => file_sha256(artifacts.weights_path),
                "model.onnx" => onnx_sha256,
                "model_architecture.txt" => file_sha256(architecture_path),
                "onnx_io_spec.json" => file_sha256(onnx_spec_path),
                "config.json" => file_sha256(joinpath(size_dir, "config.json")),
                "x_set_scaler.pkl" => file_sha256(x_scaler_path),
                "xi_set_scaler.pkl" => file_sha256(xi_scaler_path),
                "output_scaler.pkl" => file_sha256(y_scaler_path),
            ),
        )
        logmsg(
            "Loaded strict DeepSet artifacts for size $sz | best_model_sha256=" *
            bundle[sz]["artifact_sha256"]["best_model.pth"],
        )
    end
    return bundle
end

function benchmark_feature_values(feature_name::String, instance_data)::Vector{Float64}
    if feature_name == "x" || feature_name == "uncertainty"
        return [0.0, 1.0]
    elseif feature_name == "original_capacity"
        return [Float64(instance_data["C"])]
    elseif feature_name == "gamma"
        return [Float64(instance_data["budget_uncertainity_parameter"])]
    end
    haskey(instance_data, feature_name) ||
        error("Benchmark instance missing DeepSet feature '$feature_name'.")
    return Float64.(instance_data[feature_name])
end

function audit_benchmark_distribution_coverage(instances, deepset_artifacts)
    report = OrderedDict{String, Any}()
    global_max_overshoot = 0.0

    for sz in sort(collect(keys(deepset_artifacts)))
        bundle = deepset_artifacts[sz]
        artifacts = bundle["artifacts"]
        size_instances = [
            instance_data for (instance_key, instance_data) in instances if Int(instance_key[1]) == sz
        ]
        isempty(size_instances) && error("No benchmark instances found for size $sz.")

        size_report = OrderedDict{String, Any}()
        for (set_name, feature_order, scaler) in (
            ("x", artifacts.x_feature_order, bundle["x_scaler"]),
            ("xi", artifacts.xi_feature_order, bundle["xi_scaler"]),
        )
            scaler_min = vec(Float64.(Array(scaler[:min_])))
            scaler_max = vec(Float64.(Array(scaler[:max_])))
            for (j, feature_name) in enumerate(feature_order)
                values = reduce(
                    vcat,
                    [benchmark_feature_values(feature_name, instance_data) for instance_data in size_instances],
                )
                below_count = count(v -> v < scaler_min[j] - 1e-8, values)
                above_count = count(v -> v > scaler_max[j] + 1e-8, values)
                if below_count > 0 || above_count > 0
                    span = max(scaler_max[j] - scaler_min[j], 1e-8)
                    overshoot = max(
                        max((scaler_min[j] - minimum(values)) / span, 0.0),
                        max((maximum(values) - scaler_max[j]) / span, 0.0),
                    )
                    global_max_overshoot = max(global_max_overshoot, overshoot)
                    size_report["$(set_name):$(feature_name)"] = OrderedDict(
                        "below_count" => below_count,
                        "above_count" => above_count,
                        "normalized_overshoot" => overshoot,
                        "benchmark_min" => minimum(values),
                        "benchmark_max" => maximum(values),
                        "training_min" => scaler_min[j],
                        "training_max" => scaler_max[j],
                    )
                end
            end
        end
        report[string(sz)] = size_report
    end

    return report, global_max_overshoot
end

function inverse_scale_output(y_scaler, y_scaled::Float64)
    y_raw = y_scaler[:inverse_transform](reshape([y_scaled], 1, 1))
    y_raw_arr = Array(y_raw)
    return Float64(y_raw_arr[1])
end

function deepset_target_column(deepset_bundle::Dict{String, Any})::String
    artifacts = deepset_bundle["artifacts"]
    target_column = string(get(artifacts.cfg, "target_column", ""))
    target_column == "second_stage_obj" ||
        error("Loaded DeepSet target_column must be second_stage_obj; found '$target_column'.")
    return target_column
end

function first_stage_objective_value(first_stage_decision, f, p_bar)::Float64
    x_binary = Float64.(first_stage_decision .>= 0.5)
    return sum((f[i] - p_bar[i]) * x_binary[i] for i in eachindex(x_binary))
end

function deepset_total_objective_from_raw_target(
    deepset_bundle::Dict{String, Any},
    raw_target_value::Float64,
    first_stage_decision,
    f,
    p_bar,
)::Float64
    target_column = deepset_target_column(deepset_bundle)
    if target_column == "second_stage_obj"
        return raw_target_value + first_stage_objective_value(first_stage_decision, f, p_bar)
    end
    error(
        "Unsupported DeepSet target_column='$target_column'. " *
        "Standalone experiment supports only 'second_stage_obj'.",
    )
end

function deepset_total_objective_from_scaled(
    deepset_bundle::Dict{String, Any},
    y_scaled::Float64,
    first_stage_decision,
    f,
    p_bar,
)::Float64
    raw_target_value = inverse_scale_output(deepset_bundle["y_scaler"], y_scaled)
    return deepset_total_objective_from_raw_target(
        deepset_bundle,
        raw_target_value,
        first_stage_decision,
        f,
        p_bar,
    )
end

function sanitize_budgeted_uncertainty(values::Vector{Float64}, gamma::Float64)
    cleaned = clamp.(values, 0.0, 1.0)
    total = sum(cleaned)
    if total > gamma && total > 0.0
        cleaned .*= gamma / total
    end
    return cleaned, maximum(abs.(cleaned .- values))
end

@inline function deepset_feature_value(
    feature_name::String,
    i::Int,
    x_binary::Vector{Float64},
    uncertainty::Vector{Float64},
    f::Vector{Float64},
    p_bar::Vector{Float64},
    t::Vector{Float64},
    p_hat::Vector{Float64},
    w::Vector{Float64},
    C::Float64,
    gamma::Float64,
)
    if feature_name == "x"
        return x_binary[i]
    elseif feature_name == "uncertainty"
        return uncertainty[i]
    elseif feature_name == "f"
        return f[i]
    elseif feature_name == "p_bar"
        return p_bar[i]
    elseif feature_name == "t"
        return t[i]
    elseif feature_name == "p_hat"
        return p_hat[i]
    elseif feature_name == "w"
        return w[i]
    elseif feature_name == "original_capacity"
        return C
    elseif feature_name == "gamma"
        return gamma
    else
        error("Unknown DeepSet feature name: $feature_name")
    end
end

function build_scaled_deepset_inputs(
    first_stage_decision,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w,
    gamma,
    artifacts,
    x_scaler,
    xi_scaler
)
    n = length(first_stage_decision)
    x_binary = Float64.(first_stage_decision .>= 0.5)
    zero_unc = zeros(Float64, n)

    X_raw = Matrix{Float64}(undef, n, artifacts.x_in_dim)
    for i in 1:n, j in 1:artifacts.x_in_dim
        feat = artifacts.x_feature_order[j]
        X_raw[i, j] = deepset_feature_value(
            feat, i, x_binary, zero_unc, f, p_bar, t, p_hat, w, C, gamma
        )
    end

    XI_base_raw = Matrix{Float64}(undef, n, artifacts.xi_in_dim)
    for i in 1:n, j in 1:artifacts.xi_in_dim
        feat = artifacts.xi_feature_order[j]
        XI_base_raw[i, j] = deepset_feature_value(
            feat, i, x_binary, zero_unc, f, p_bar, t, p_hat, w, C, gamma
        )
    end

    X_scaled = Float64.(Array(x_scaler[:transform](X_raw)))
    XI_base_scaled = Float64.(Array(xi_scaler[:transform](XI_base_raw)))

    # Training pipeline preserved binary x column without scaling.
    x_bin_col = findfirst(==("x"), artifacts.x_feature_order)
    if x_bin_col !== nothing
        X_scaled[:, x_bin_col] .= x_binary
    end

    return x_binary, X_scaled, XI_base_scaled
end

function forward_linear_rows(layers, inputs::Matrix{Float64}; relu_on_last::Bool)
    current = inputs
    for (k, layer) in enumerate(layers)
        current = current * transpose(layer.W) .+ reshape(layer.b, 1, :)
        if relu_on_last || k < length(layers)
            current = max.(current, 0.0)
        end
    end
    return current
end

function forward_linear_vector(layers, input::Vector{Float64}; relu_on_last::Bool)
    current = input
    for (k, layer) in enumerate(layers)
        current = layer.W * current + layer.b
        if relu_on_last || k < length(layers)
            current = max.(current, 0.0)
        end
    end
    return current
end

function forward_deepset_from_loaded_weights(artifacts, X_scaled, XI_scaled)
    x_phi = forward_linear_rows(artifacts.first_phi, Float64.(X_scaled); relu_on_last = true)
    xi_phi =
        forward_linear_rows(artifacts.scenario_phi, Float64.(XI_scaled); relu_on_last = true)
    x_sum = vec(sum(x_phi; dims = 1))
    xi_sum = vec(sum(xi_phi; dims = 1))
    x_rho = forward_linear_vector(artifacts.first_rho, x_sum; relu_on_last = true)
    xi_rho = forward_linear_vector(artifacts.scenario_rho, xi_sum; relu_on_last = true)
    value = forward_linear_vector(
        artifacts.value_layers,
        vcat(x_rho, xi_rho);
        relu_on_last = false,
    )
    length(value) == 1 || error("DeepSet value network must return one output.")
    return value[1]
end

function validate_onnx_weight_equivalence!(instances, deepset_artifacts; tolerance::Float64 = 1e-5)
    report = OrderedDict{String, Any}()
    for sz in sort(collect(keys(deepset_artifacts)))
        instance_data = first(
            instance_data for (instance_key, instance_data) in instances if Int(instance_key[1]) == sz
        )
        bundle = deepset_artifacts[sz]
        artifacts = bundle["artifacts"]
        n = sz
        _, X_scaled, XI_scaled = build_scaled_deepset_inputs(
            zeros(Float64, n),
            Float64.(instance_data["f"]),
            Float64.(instance_data["p_bar"]),
            Float64.(instance_data["t"]),
            Float64.(instance_data["p_hat"]),
            Float64(instance_data["C"]),
            Float64.(instance_data["w"]),
            Float64(instance_data["budget_uncertainity_parameter"]),
            artifacts,
            bundle["x_scaler"],
            bundle["xi_scaler"],
        )
        weights_output = forward_deepset_from_loaded_weights(artifacts, X_scaled, XI_scaled)
        input_dict = Dict(
            "x_vars" => Float32.(reshape(X_scaled, 1, n, artifacts.x_in_dim)),
            "xi_vars" => Float32.(reshape(XI_scaled, 1, n, artifacts.xi_in_dim)),
            "x_mask" => ones(Float32, 1, n),
            "xi_mask" => ones(Float32, 1, n),
        )
        onnx_output = Float64(bundle["onnx_model"](input_dict)["output"][1])
        abs_diff = abs(weights_output - onnx_output)
        abs_diff <= tolerance ||
            error(
                "ONNX/best_model.pth mismatch for size $sz: abs_diff=$abs_diff, tolerance=$tolerance",
            )
        report[string(sz)] = OrderedDict(
            "weights_output_scaled" => weights_output,
            "onnx_output_scaled" => onnx_output,
            "absolute_difference" => abs_diff,
        )
    end
    return report
end

function deepset_forward_pass_adversarial_subset(
    deepset_bundle::Dict{String, Any},
    first_stage_decision,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w,
    gamma,
    uncertainties;
    batch_size::Int = 256,
)
    onnx_model = deepset_bundle["onnx_model"]
    xi_scaler = deepset_bundle["xi_scaler"]
    y_scaler = deepset_bundle["y_scaler"]

    U = Matrix{Float64}(uncertainties) # rows = scenarios
    num_uncertainties, n = size(U)
    num_uncertainties > 0 || error("Empty uncertainty matrix in DeepSet forward pass")

    artifacts = deepset_bundle["artifacts"]
    x_binary, X_scaled, _ = build_scaled_deepset_inputs(
        first_stage_decision, f, p_bar, t, p_hat, C, w, gamma, artifacts, deepset_bundle["x_scaler"], xi_scaler
    )

    x_vars_template = Float32.(reshape(X_scaled, 1, n, artifacts.x_in_dim))
    scores_scaled = Float64[]
    sizehint!(scores_scaled, num_uncertainties)

    for start_idx in 1:batch_size:num_uncertainties
        end_idx = min(start_idx + batch_size - 1, num_uncertainties)
        b = end_idx - start_idx + 1

        XI_raw_flat = Matrix{Float64}(undef, b * n, artifacts.xi_in_dim)
        row_idx = 1
        for s in start_idx:end_idx
            u = vec(U[s, :])
            for i in 1:n
                for j in 1:artifacts.xi_in_dim
                    feat = artifacts.xi_feature_order[j]
                    XI_raw_flat[row_idx, j] = deepset_feature_value(
                        feat, i, x_binary, u, f, p_bar, t, p_hat, w, C, gamma
                    )
                end
                row_idx += 1
            end
        end

        XI_scaled_flat = Float32.(Array(xi_scaler[:transform](XI_raw_flat)))
        xi_vars_batch = reshape(XI_scaled_flat, b, n, artifacts.xi_in_dim)

        x_vars_batch = Array{Float32}(undef, b, n, artifacts.x_in_dim)
        x_vars_batch .= x_vars_template
        x_mask_batch = ones(Float32, b, n)
        xi_mask_batch = ones(Float32, b, n)

        input_dict = Dict(
            "x_vars" => x_vars_batch,
            "xi_vars" => xi_vars_batch,
            "x_mask" => x_mask_batch,
            "xi_mask" => xi_mask_batch,
        )

        raw_output = onnx_model(input_dict)["output"]
        append!(scores_scaled, vec(Float64.(raw_output)))
    end

    raw_targets_unscaled =
        vec(Float64.(Array(y_scaler[:inverse_transform](reshape(scores_scaled, :, 1)))))
    scores_unscaled = [
        deepset_total_objective_from_raw_target(
            deepset_bundle,
            raw_value,
            first_stage_decision,
            f,
            p_bar,
        ) for raw_value in raw_targets_unscaled
    ]
    idx_max = argmax(scores_unscaled)

    return OrderedDict(
        "max_objective_value" => scores_unscaled[idx_max],
        "selected_uncertainty" => vec(U[idx_max, :]),
        "objective_values" => scores_unscaled,
        "objective_values_scaled" => scores_scaled,
    )
end

function solve_master_accelerated_CCG_with_lagrangian_deepset(
    master_phase1_env,
    master_exact_env,
    instance_size,
    master_uncertainty_dict,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w,
    gamma,
    category,
    lambda,
    lambda_multiplier,
    ml_model_score,
    inst_scaler_score,
    uncty_scaler_score,
    out_scaler_score,
    deepset_bundle,
)
    num_master_uncertainty = length(master_uncertainty_dict)
    master_uncertainty_matrix = hcat(collect(values(sort(master_uncertainty_dict)))...)' # rows=scenarios

    instance_vec = make_instance_vec(f, p_bar, t, p_hat, C, w, gamma; category = category)
    severity_scores = severity_scores_ml_model(
        ml_model_score,
        instance_vec,
        master_uncertainty_matrix,
        inst_scaler_score,
        uncty_scaler_score,
        out_scaler_score,
    )

    master_model_phase1 = formulate_master_phase_1_lagrangian(
        master_phase1_env,
        master_uncertainty_matrix,
        severity_scores,
        lambda,
        lambda_multiplier,
        instance_size,
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
    )

    master_result_list = []

    for iter_num in 1:num_master_uncertainty
        result_master_dict = OrderedDict()

        optimize!(master_model_phase1)
        index = findall(val -> isapprox(val, 1.0; atol = 1E-4), abs.(value.(master_model_phase1[:z])))
        @assert length(index) == 1 "TU of z not satisfied => Multiple or no indices selected"
        @assert isapprox(sum(value.(master_model_phase1[:z])), 1; atol = 1E-5) "TU of z not satisfied => Sum of z not equal to 1"

        for i in 1:length(master_model_phase1[:z])
            @assert(
                isapprox(value.(master_model_phase1[:z])[i], 0; atol = 1E-4) ||
                isapprox(value.(master_model_phase1[:z])[i], 1; atol = 1E-4),
                "TU of z not satisfied => z not binary",
            )
        end

        decision_phase1 = abs.(value.(master_model_phase1[:X]))
        ua_uncertainty_phase1 = value.(master_model_phase1[:ua])
        z_uncertainty_list = value.(master_model_phase1[:z])

        result_master_dict["iteration"] = iter_num
        result_master_dict["master_decision_phase1"] = decision_phase1
        result_master_dict["selected_uncertainty_phase1"] = ua_uncertainty_phase1
        result_master_dict["z_list_phase1"] = z_uncertainty_list
        result_master_dict["objective_value_phase1_lagrangian"] = objective_value(master_model_phase1)

        master_solution_phase2 = deepset_forward_pass_adversarial_subset(
            deepset_bundle,
            decision_phase1,
            f,
            p_bar,
            t,
            p_hat,
            C,
            w,
            gamma,
            master_uncertainty_matrix,
        )

        result_master_dict["objective_value_master_second_stage"] = master_solution_phase2["max_objective_value"]
        result_master_dict["selected_uncertainty_phase2"] = master_solution_phase2["selected_uncertainty"]
        result_master_dict["all_phase2_objective_values"] = master_solution_phase2["objective_values"]

        push!(master_result_list, result_master_dict)

        ua_diff = abs.(result_master_dict["selected_uncertainty_phase1"] - result_master_dict["selected_uncertainty_phase2"])
        ua_diff_sum = sum(ua_diff)
        if isapprox(ua_diff_sum, 0; atol = 1e-4)
            break
        end

        @constraint(master_model_phase1, master_model_phase1[:z][index[1]] == 0)
    end

    last_dict = master_result_list[end]
    master_model_for_obj = solve_master_exact(
        master_exact_env,
        instance_size,
        Dict(1 => last_dict["selected_uncertainty_phase1"]),
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
    )
    last_dict["master_decision_phase1"] = master_model_for_obj["first_stage_decision"]
    last_dict["objective_value"] = master_model_for_obj["objective_value"]
    master_result_list[end] = last_dict
    return master_result_list
end

function solve_adversarial_budget_nn_mip(
    adversarial_env::Gurobi.Env,
    deepset_bundle::Dict{String, Any},
    first_stage_decision,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w,
    gamma;
    time_limit_sec::Float64 = 200.0,
    verbose::Bool = false,
)
    ap_ctx = init_adversarial_budget_nn_mip_context(
        adversarial_env,
        deepset_bundle,
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
        gamma;
        time_limit_sec = time_limit_sec,
        verbose = verbose,
    )
    return solve_adversarial_budget_nn_mip!(
        ap_ctx,
        deepset_bundle,
        first_stage_decision,
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
        gamma;
        warm_start_uncertainty = nothing,
    )
end

function compute_ap_mip_scaled_bounds(
    deepset_bundle::Dict{String, Any},
    n::Int,
    f::Vector{Float64},
    p_bar::Vector{Float64},
    t::Vector{Float64},
    p_hat::Vector{Float64},
    C::Float64,
    w::Vector{Float64},
    gamma::Float64,
)
    artifacts = deepset_bundle["artifacts"]
    x_scaler = deepset_bundle["x_scaler"]
    xi_scaler = deepset_bundle["xi_scaler"]

    x_all_zero = zeros(Float64, n)
    x_all_one = ones(Float64, n)
    _, X0, XI0 = build_scaled_deepset_inputs(
        x_all_zero,
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
        gamma,
        artifacts,
        x_scaler,
        xi_scaler,
    )
    _, X1, XI1 = build_scaled_deepset_inputs(
        x_all_one,
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
        gamma,
        artifacts,
        x_scaler,
        xi_scaler,
    )

    Xmin = min.(X0, X1)
    Xmax = max.(X0, X1)
    XImin = min.(XI0, XI1)
    XImax = max.(XI0, XI1)

    xL = vec(minimum(Xmin; dims = 1)) .- 1e-6
    xU = vec(maximum(Xmax; dims = 1)) .+ 1e-6
    xiL = vec(minimum(XImin; dims = 1)) .- 1e-6
    xiU = vec(maximum(XImax; dims = 1)) .+ 1e-6

    # Keep at least the nominal scaled training box.
    xL = min.(xL, 0.0)
    xU = max.(xU, 1.0)
    xiL = min.(xiL, 0.0)
    xiU = max.(xiU, 1.0)

    j_unc = findfirst(==("uncertainty"), artifacts.xi_feature_order)
    j_unc === nothing && error("'uncertainty' not found in xi feature order")

    xi_min = Float64.(Array(xi_scaler[:min_]))
    xi_max = Float64.(Array(xi_scaler[:max_]))
    unc_min = xi_min[j_unc]
    unc_max = xi_max[j_unc]
    unc_denom = max(unc_max - unc_min, 1e-8)
    scaled_lb = min((0.0 - unc_min) / unc_denom, (1.0 - unc_min) / unc_denom)
    scaled_ub = max((0.0 - unc_min) / unc_denom, (1.0 - unc_min) / unc_denom)
    xiL[j_unc] = min(xiL[j_unc], scaled_lb)
    xiU[j_unc] = max(xiU[j_unc], scaled_ub)

    return (
        xL = xL,
        xU = xU,
        xiL = xiL,
        xiU = xiU,
        j_unc = j_unc,
        unc_min = unc_min,
        unc_max = unc_max,
        unc_denom = unc_denom,
        scaled_lb = scaled_lb,
        scaled_ub = scaled_ub,
    )
end

function init_adversarial_budget_nn_mip_context(
    adversarial_env::Gurobi.Env,
    deepset_bundle::Dict{String, Any},
    f::Vector{Float64},
    p_bar::Vector{Float64},
    t::Vector{Float64},
    p_hat::Vector{Float64},
    C::Float64,
    w::Vector{Float64},
    gamma::Float64;
    time_limit_sec::Float64 = 200.0,
    verbose::Bool = false,
    retry_on_no_solution::Bool = false,
    retry_time_limit_sec::Float64 = 400.0,
    retry_mip_focus::Int = 1,
    retry_heuristics::Float64 = 0.5,
    mip_relative_gap::Float64 = -1.0,
    mip_absolute_gap::Float64 = -1.0,
)
    artifacts = deepset_bundle["artifacts"]
    y_scaler = deepset_bundle["y_scaler"]
    n = length(f)
    all(length(v) == n for v in (p_bar, t, p_hat, w)) ||
        error("Instance feature vectors must all have length $n.")
    0.0 <= gamma <= n ||
        error("Budget gamma must satisfy 0 <= gamma <= instance size; got gamma=$gamma, n=$n.")
    artifacts.max_items == n ||
        error("Loaded DeepSet max_items=$(artifacts.max_items) does not match instance size $n.")
    bounds = compute_ap_mip_scaled_bounds(deepset_bundle, n, f, p_bar, t, p_hat, C, w, gamma)

    model, yhat, vars = build_deepset_milp(
        artifacts;
        gurobi_env = adversarial_env,
        Nx = n,
        Nxi = n,
        active_Nx = n,
        active_Nxi = n,
        xL = bounds.xL,
        xU = bounds.xU,
        xiL = bounds.xiL,
        xiU = bounds.xiU,
        enforce_binary_x_feature = false,
        # mx and mxi are fixed to 1.0 in this AP context.
        link_inputs_to_masks = false,
        output_flag = verbose ? 1 : 0,
        time_limit_sec = time_limit_sec,
    )
    set_optimizer_attribute(model, "DualReductions", 0)
    set_optimizer_attribute(model, "InfUnbdInfo", 1)
    if mip_relative_gap >= 0.0
        set_optimizer_attribute(model, "MIPGap", mip_relative_gap)
    end
    if mip_absolute_gap >= 0.0
        set_optimizer_attribute(model, "MIPGapAbs", mip_absolute_gap)
    end

    for i in 1:n
        fix(vars.mx[i], 1.0; force = true)
        fix(vars.mxi[i], 1.0; force = true)
    end

    @variable(model, u_raw[1:n], lower_bound = 0.0, upper_bound = 1.0)
    @constraint(model, [i = 1:n], vars.XI[i, bounds.j_unc] == (u_raw[i] - bounds.unc_min) / bounds.unc_denom)
    @constraint(model, sum(u_raw[i] for i in 1:n) <= gamma)
    @objective(model, Max, yhat)

    return Dict{String, Any}(
        "model" => model,
        "yhat" => yhat,
        "vars" => vars,
        "u_raw" => u_raw,
        "n" => n,
        "j_unc" => bounds.j_unc,
        "unc_min" => bounds.unc_min,
        "unc_max" => bounds.unc_max,
        "unc_denom" => bounds.unc_denom,
        "scaled_lb" => bounds.scaled_lb,
        "scaled_ub" => bounds.scaled_ub,
        "xL" => bounds.xL,
        "xU" => bounds.xU,
        "xiL" => bounds.xiL,
        "xiU" => bounds.xiU,
        "y_scaler" => y_scaler,
        "base_time_limit_sec" => time_limit_sec,
        "retry_on_no_solution" => retry_on_no_solution,
        "retry_time_limit_sec" => retry_time_limit_sec,
        "retry_mip_focus" => retry_mip_focus,
        "retry_heuristics" => retry_heuristics,
        "retry_start_node_limit" => deepset_mip_retry_start_node_limit,
        "retry_norel_heur_time_sec" => deepset_mip_retry_norel_heur_time_sec,
        "mip_relative_gap" => mip_relative_gap,
        "mip_absolute_gap" => mip_absolute_gap,
    )
end

function update_adversarial_budget_fixed_inputs!(
    ap_ctx::Dict{String, Any},
    deepset_bundle::Dict{String, Any},
    first_stage_decision,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w,
    gamma,
)
    artifacts = deepset_bundle["artifacts"]
    x_scaler = deepset_bundle["x_scaler"]
    xi_scaler = deepset_bundle["xi_scaler"]

    _, X_scaled, XI_base_scaled = build_scaled_deepset_inputs(
        first_stage_decision,
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
        gamma,
        artifacts,
        x_scaler,
        xi_scaler,
    )

    vars = ap_ctx["vars"]
    n = ap_ctx["n"]
    j_unc = ap_ctx["j_unc"]

    for i in 1:n
        for j in 1:artifacts.x_in_dim
            fix(vars.X[i, j], X_scaled[i, j]; force = true)
        end
        for j in 1:artifacts.xi_in_dim
            if j != j_unc
                fix(vars.XI[i, j], XI_base_scaled[i, j]; force = true)
            end
        end
    end
    return X_scaled, XI_base_scaled
end

function solve_adversarial_budget_nn_mip!(
    ap_ctx::Dict{String, Any},
    deepset_bundle::Dict{String, Any},
    first_stage_decision,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w,
    gamma;
    warm_start_uncertainty::Union{Nothing, Vector{Float64}} = nothing,
)
    model = ap_ctx["model"]
    yhat = ap_ctx["yhat"]
    vars = ap_ctx["vars"]
    u_raw = ap_ctx["u_raw"]
    y_scaler = ap_ctx["y_scaler"]
    artifacts = deepset_bundle["artifacts"]
    n = ap_ctx["n"]
    j_unc = ap_ctx["j_unc"]
    unc_min = ap_ctx["unc_min"]
    unc_max = ap_ctx["unc_max"]
    unc_denom = ap_ctx["unc_denom"]
    scaled_lb = ap_ctx["scaled_lb"]
    scaled_ub = ap_ctx["scaled_ub"]
    base_time_limit_sec = Float64(ap_ctx["base_time_limit_sec"])
    retry_on_no_solution = Bool(ap_ctx["retry_on_no_solution"])
    retry_time_limit_sec = Float64(ap_ctx["retry_time_limit_sec"])
    retry_mip_focus = Int(ap_ctx["retry_mip_focus"])
    retry_heuristics = Float64(ap_ctx["retry_heuristics"])
    retry_start_node_limit = Int(ap_ctx["retry_start_node_limit"])
    retry_norel_heur_time_sec = Float64(ap_ctx["retry_norel_heur_time_sec"])
    retry_used = false

    X_scaled, XI_base_scaled = update_adversarial_budget_fixed_inputs!(
        ap_ctx,
        deepset_bundle,
        first_stage_decision,
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
        gamma,
    )

    # This is only a Gurobi incumbent start. It does not restrict the continuous
    # budgeted-polytope adversarial uncertainty variables to a discrete scenario.
    if warm_start_uncertainty !== nothing && length(warm_start_uncertainty) == n
        for i in 1:n
            u0 = clamp(warm_start_uncertainty[i], 0.0, 1.0)
            set_start_value(u_raw[i], u0)
            set_start_value(vars.XI[i, j_unc], (u0 - unc_min) / unc_denom)
        end
    end

    optimize!(model)

    term = termination_status(model)
    pstat = primal_status(model)
    feasible = (pstat == MOI.FEASIBLE_POINT || pstat == MOI.NEARLY_FEASIBLE_POINT)

    if !feasible &&
       term == MOI.TIME_LIMIT &&
       retry_on_no_solution &&
       retry_time_limit_sec > base_time_limit_sec + 1e-9
        retry_used = true
        logmsg(
            "NN-MILP AP returned TIME_LIMIT without a feasible incumbent (primal_status=$(pstat)); " *
            "retrying once with TimeLimit=$(retry_time_limit_sec) sec, MIPFocus=$(retry_mip_focus), " *
            "Heuristics=$(retry_heuristics), StartNodeLimit=$(retry_start_node_limit), " *
            "NoRelHeurTime=$(retry_norel_heur_time_sec) (base=$(base_time_limit_sec) sec).",
        )
        set_optimizer_attribute(model, "TimeLimit", retry_time_limit_sec)
        set_optimizer_attribute(model, "MIPFocus", retry_mip_focus)
        set_optimizer_attribute(model, "Heuristics", retry_heuristics)
        if retry_start_node_limit >= 0
            # The AP model only gives Gurobi a partial start on the uncertainty variables.
            # Allow extra start-completion effort for the rare no-incumbent cases.
            set_optimizer_attribute(model, "StartNodeLimit", retry_start_node_limit)
        end
        if retry_norel_heur_time_sec > 0.0
            set_optimizer_attribute(model, "NoRelHeurTime", retry_norel_heur_time_sec)
        end
        optimize!(model)
        term = termination_status(model)
        pstat = primal_status(model)
        feasible = (pstat == MOI.FEASIBLE_POINT || pstat == MOI.NEARLY_FEASIBLE_POINT)
    end

    if !feasible
        xL_ctx = ap_ctx["xL"]
        xU_ctx = ap_ctx["xU"]
        xiL_ctx = ap_ctx["xiL"]
        xiU_ctx = ap_ctx["xiU"]
        logmsg(
            "NN-MILP no-incumbent diagnostics: term=$(term), pstat=$(pstat), gamma=$(gamma), " *
            "unc_min=$(unc_min), unc_max=$(unc_max), scaled_lb=$(scaled_lb), scaled_ub=$(scaled_ub)",
        )
        logmsg(
            "X_scaled range=[$(minimum(X_scaled)), $(maximum(X_scaled))], " *
            "XI_base_scaled range=[$(minimum(XI_base_scaled)), $(maximum(XI_base_scaled))]",
        )
        logmsg(
            "xL range=[$(minimum(xL_ctx)), $(maximum(xL_ctx))], " *
            "xU range=[$(minimum(xU_ctx)), $(maximum(xU_ctx))], " *
            "xiL range=[$(minimum(xiL_ctx)), $(maximum(xiL_ctx))], " *
            "xiU range=[$(minimum(xiU_ctx)), $(maximum(xiU_ctx))]",
        )
        error("NN-MILP adversarial solve returned no feasible incumbent: status $(term) / $(pstat)")
    end

    selected_uncertainty_raw = Float64[value(u_raw[i]) for i in 1:n]
    selected_uncertainty, uncertainty_adjustment_max =
        sanitize_budgeted_uncertainty(selected_uncertainty_raw, Float64(gamma))
    obj_scaled = Float64(value(yhat))
    XI_solution_scaled = copy(XI_base_scaled)
    for i in 1:n
        XI_solution_scaled[i, j_unc] = (selected_uncertainty_raw[i] - unc_min) / unc_denom
    end
    direct_weights_obj_scaled =
        forward_deepset_from_loaded_weights(artifacts, X_scaled, XI_solution_scaled)
    embedding_validation_abs_diff = abs(obj_scaled - direct_weights_obj_scaled)
    embedding_validation_tolerance = 1e-4
    embedding_validation_abs_diff <= embedding_validation_tolerance ||
        error(
            "DeepSet NN-MILP objective does not match direct best_model.pth forward pass: " *
            "mip=$obj_scaled, direct=$direct_weights_obj_scaled, " *
            "abs_diff=$embedding_validation_abs_diff, tolerance=$embedding_validation_tolerance",
        )
    obj_unscaled = deepset_total_objective_from_scaled(
        deepset_bundle,
        obj_scaled,
        first_stage_decision,
        f,
        p_bar,
    )
    objective_bound_scaled = try
        Float64(objective_bound(model))
    catch
        NaN
    end
    objective_bound_unscaled =
        isfinite(objective_bound_scaled) ?
        deepset_total_objective_from_scaled(
            deepset_bundle,
            objective_bound_scaled,
            first_stage_decision,
            f,
            p_bar,
        ) :
        NaN
    solver_relative_gap = try
        Float64(relative_gap(model))
    catch
        NaN
    end
    solver_time_sec = try
        Float64(solve_time(model))
    catch
        NaN
    end
    solver_node_count = try
        Float64(node_count(model))
    catch
        NaN
    end
    is_optimal = term == MOI.OPTIMAL && feasible
    solution_quality = if is_optimal
        "optimal_surrogate_adversary"
    elseif term == MOI.TIME_LIMIT
        "time_limited_surrogate_incumbent"
    else
        "nonoptimal_surrogate_incumbent"
    end

    # A retry changes the persistent model attribute; restore the configured base limit.
    if retry_used
        set_optimizer_attribute(model, "TimeLimit", base_time_limit_sec)
    end

    return OrderedDict(
        "max_objective_value" => obj_unscaled,
        "max_objective_value_scaled" => obj_scaled,
        "direct_weights_objective_scaled" => direct_weights_obj_scaled,
        "embedding_validation_abs_diff" => embedding_validation_abs_diff,
        "embedding_validation_tolerance" => embedding_validation_tolerance,
        "objective_bound" => objective_bound_unscaled,
        "objective_bound_scaled" => objective_bound_scaled,
        "selected_uncertainty" => selected_uncertainty,
        "selected_uncertainty_raw_sum" => sum(selected_uncertainty_raw),
        "selected_uncertainty_adjustment_max" => uncertainty_adjustment_max,
        "sum_uncertainty" => sum(selected_uncertainty),
        "termination_status" => string(term),
        "primal_status" => string(pstat),
        "is_optimal" => is_optimal,
        "solution_quality" => solution_quality,
        "solver_relative_gap" => solver_relative_gap,
        "solver_time_seconds" => solver_time_sec,
        "solver_node_count" => solver_node_count,
        "retry_used" => retry_used,
    )
end

function build_lp_ascent_context_from_bundle(
    deepset_bundle::Dict{String, Any};
    num_restarts::Int,
    max_iter::Int,
    tol_improve::Float64,
    step_tol::Float64,
    step_sizes::Vector{Float64},
    seed::Int,
)
    artifacts = deepset_bundle["artifacts"]
    j_unc = findfirst(==("uncertainty"), artifacts.xi_feature_order)
    j_unc === nothing && error("'uncertainty' not found in DeepSet xi_feature_order.")
    training_script_path =
        joinpath(working_dir, "scripts", "second_stage_deepset", "py_training_deepset_all_sizes.py")
    model = build_deepset_torch_model(artifacts, training_script_path)
    return Dict{String, Any}(
        "model" => model,
        "j_unc" => j_unc,
        "num_restarts" => num_restarts,
        "max_iter" => max_iter,
        "tol_improve" => tol_improve,
        "step_tol" => step_tol,
        "step_sizes" => step_sizes,
        "seed" => seed,
    )
end

function inverse_transform_deepset_output(y_scaler, obj_scaled::Float64)
    arr = Array(y_scaler[:inverse_transform](reshape([obj_scaled], :, 1)))
    return Float64(arr[1])
end

function solve_adversarial_budget_lp_ascent!(
    lp_ctx::Dict{String, Any},
    deepset_bundle::Dict{String, Any},
    first_stage_decision,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w,
    gamma;
    initial_uncertainties::Vector{Vector{Float64}} = Vector{Vector{Float64}}(),
)
    artifacts = deepset_bundle["artifacts"]
    x_scaler = deepset_bundle["x_scaler"]
    xi_scaler = deepset_bundle["xi_scaler"]
    n = length(first_stage_decision)

    bounds = compute_ap_mip_scaled_bounds(deepset_bundle, n, f, p_bar, t, p_hat, C, w, gamma)
    _, X_scaled, XI_base_scaled = build_scaled_deepset_inputs(
        first_stage_decision,
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
        gamma,
        artifacts,
        x_scaler,
        xi_scaler,
    )

    seed_points = Vector{Vector{Float64}}()
    for u in initial_uncertainties
        length(u) == n || continue
        cleaned, _ = sanitize_budgeted_uncertainty(Float64.(u), Float64(gamma))
        push!(seed_points, cleaned)
    end

    ascent_out = solve_deepset_lp_ascent_from_arrays(
        lp_ctx["model"],
        X_scaled,
        ones(Float64, n),
        XI_base_scaled,
        Int(lp_ctx["j_unc"]),
        n,
        Float64(gamma);
        num_restarts = Int(lp_ctx["num_restarts"]),
        max_iter = Int(lp_ctx["max_iter"]),
        tol_improve = Float64(lp_ctx["tol_improve"]),
        step_tol = Float64(lp_ctx["step_tol"]),
        step_sizes = Vector{Float64}(lp_ctx["step_sizes"]),
        seed = Int(lp_ctx["seed"]),
        initial_points = seed_points,
        uncertainty_scale_offset = Float64(bounds.unc_min),
        uncertainty_scale_denom = Float64(bounds.unc_denom),
        verbose = false,
    )

    selected_uncertainty, uncertainty_adjustment_max =
        sanitize_budgeted_uncertainty(Float64.(ascent_out["xi_uncertainty"]), Float64(gamma))
    obj_scaled = Float64(ascent_out["objective_scaled"])
    obj_unscaled = deepset_total_objective_from_scaled(
        deepset_bundle,
        obj_scaled,
        first_stage_decision,
        f,
        p_bar,
    )

    restart_candidates = OrderedDict{String, Any}[]
    for restart_record in ascent_out["restart_solutions"]
        restart_uncertainty, restart_adjustment = sanitize_budgeted_uncertainty(
            Float64.(restart_record["xi_uncertainty"]),
            Float64(gamma),
        )
        restart_obj_scaled = Float64(restart_record["objective"])
        restart_obj_unscaled = deepset_total_objective_from_scaled(
            deepset_bundle,
            restart_obj_scaled,
            first_stage_decision,
            f,
            p_bar,
        )
        push!(
            restart_candidates,
            OrderedDict{String, Any}(
                "uncertainty" => restart_uncertainty,
                "predicted_objective" => restart_obj_unscaled,
                "predicted_objective_scaled" => restart_obj_scaled,
                "source" => "lp_ascent_restart",
                "restart" => Int(restart_record["restart"]),
                "restart_iterations" => Int(restart_record["iters"]),
                "sanitization_max_adjustment" => restart_adjustment,
            ),
        )
    end

    return OrderedDict(
        "max_objective_value" => obj_unscaled,
        "max_objective_value_scaled" => obj_scaled,
        "direct_weights_objective_scaled" => obj_scaled,
        "embedding_validation_abs_diff" => 0.0,
        "embedding_validation_tolerance" => 0.0,
        "objective_bound" => obj_unscaled,
        "objective_bound_scaled" => obj_scaled,
        "selected_uncertainty" => selected_uncertainty,
        "selected_uncertainty_raw_sum" => sum(Float64.(ascent_out["xi_uncertainty"])),
        "selected_uncertainty_adjustment_max" => uncertainty_adjustment_max,
        "sum_uncertainty" => sum(selected_uncertainty),
        "termination_status" => "LP_ASCENT_COMPLETED",
        "primal_status" => "FEASIBLE_POINT",
        "is_optimal" => false,
        "solution_quality" => "heuristic_lp_ascent_surrogate",
        "solver_relative_gap" => nothing,
        "solver_time_seconds" => Float64(ascent_out["lp_ascent_stats"]["elapsed_sec"]),
        "solver_node_count" => 0.0,
        "retry_used" => false,
        "lp_ascent_stats" => ascent_out["lp_ascent_stats"],
        "restart_candidates" => restart_candidates,
    )
end

function solve_ML_accelerated_CCG_lagrangian_budget_mip(
    master_phase1_env,
    master_exact_env,
    adversarial_single_env,
    discrete_master_seed_pool,
    warm_start_num,
    instance_size,
    seed,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w,
    gamma,
    ml_model_score,
    inst_scaler_score,
    uncty_scaler_score,
    out_scaler_score,
    lambda_val,
    category,
    lambda_multiplier,
    deepset_bundle;
    master_solver::String = "ml_lagrangian",
    second_stage_solver::String = "nn_mip",
    lp_ascent_ctx::Union{Nothing, Dict{String, Any}} = nothing,
    deepset_time_limit_sec::Float64 = 200.0,
    deepset_retry_on_no_solution::Bool = false,
    deepset_retry_time_limit_sec::Float64 = 400.0,
    deepset_retry_mip_focus::Int = 1,
    deepset_retry_heuristics::Float64 = 0.5,
    deepset_mip_relative_gap::Float64 = -1.0,
    deepset_mip_absolute_gap::Float64 = -1.0,
    warm_start_uncertainties::Union{Nothing, Vector{Vector{Float64}}} = nothing,
    instance_time_limit_sec::Float64 = 600.0,
    max_ccg_iterations::Int = 100,
    heuristic_gap_tolerance::Float64 = 1e-5,
    stagnation_patience::Int = 3,
    stagnation_min_elapsed_sec::Float64 = 60.0,
    stagnation_abs_improvement::Float64 = 1e-5,
    stagnation_rel_improvement::Float64 = 1e-3,
    master_initial_pool_source::String = "<unspecified discrete pool>",
    lp_ascent_use_master_starts::Bool = true,
    lp_ascent_master_start_limit::Int = 32,
    lp_ascent_cache_by_decision::Bool = false,
    lp_ascent_seed_stride::Int = 1009,
    lp_portfolio_enabled::Bool = false,
    lp_portfolio_exact_eval_limit::Int = 10,
    lp_portfolio_predicted_top_k::Int = 6,
    lp_portfolio_diverse_k::Int = 2,
    lp_portfolio_history_k::Int = 2,
    lp_portfolio_diversity_threshold::Float64 = 0.10,
    lp_portfolio_cuts_per_iteration::Int = 3,
    lp_portfolio_dedup_digits::Int = 8,
    lp_rescue_enabled::Bool = false,
    lp_rescue_max_uses::Int = 1,
    lp_rescue_exact_eval_limit::Int = 108,
    lp_rescue_predicted_top_k::Int = 100,
    lp_rescue_diverse_k::Int = 0,
    lp_rescue_history_k::Int = 8,
    lp_rescue_cuts_per_use::Int = 1,
    lp_rescue_min_remaining_sec::Float64 = 60.0,
    lp_rescue_followup_stagnation_enabled::Bool = false,
    lp_rescue_followup_max_iterations::Int = 10,
    lp_terminal_audit_enabled::Bool = false,
    lp_terminal_audit_exact_eval_limit::Int = 108,
    lp_terminal_audit_predicted_top_k::Int = 100,
    lp_terminal_audit_diverse_k::Int = 0,
    lp_terminal_audit_history_k::Int = 8,
    lp_terminal_audit_top_candidate_limit::Int = 10,
)
    Random.seed!(seed)

    curr_iter = 0
    lower_bound = -Inf
    upper_bound = Inf
    best_observed_first_stage_decision = nothing
    best_observed_uncertainty = nothing
    best_heuristic_gap = Inf
    stagnation_count = 0
    instance_started_sec = time()
    all_adversarial_mips_optimal = true
    seen_adversarial_uncertainties = Set{String}()
    exact_candidate_cache = Dict{Tuple{String, String}, Float64}()
    rescue_uses = 0
    last_rescue_candidate_count = 0
    last_rescue_exact_gain = 0.0
    last_rescue_exact_evaluation_seconds = 0.0
    last_rescue_iteration = 0
    last_rescue_actionable_candidate_count = 0
    last_rescue_cut_count = 0
    last_rescue_best_candidate_source = nothing

    # This finite pool is used only to seed the restricted master problem.
    # The adversarial NN-MIP below independently optimizes over the full polytope.
    num_discrete_seed_uncertainties = length(discrete_master_seed_pool)
    num_discrete_seed_uncertainties > 0 || error("Discrete master seed pool is empty")
    master_uncertainty_dict = OrderedDict{Int, Vector{Float64}}()

    if warm_start_uncertainties !== nothing && !isempty(warm_start_uncertainties)
        seed_count = min(warm_start_num, length(warm_start_uncertainties))
        seed_indices = randperm(length(warm_start_uncertainties))[1:seed_count]
        for (i, source_idx) in enumerate(seed_indices)
            master_uncertainty_dict[i] = Float64.(warm_start_uncertainties[source_idx])
        end
    end

    remaining = warm_start_num - length(master_uncertainty_dict)
    if remaining > 0
        take_count = min(remaining, num_discrete_seed_uncertainties)
        warm_indices = randperm(num_discrete_seed_uncertainties)[1:take_count]
        for idx in warm_indices
            push!(
                master_uncertainty_dict,
                length(master_uncertainty_dict) + 1 => discrete_master_seed_pool[idx],
            )
        end
    end
    warm_count = length(master_uncertainty_dict)
    warm_count > 0 || error("Warm-start uncertainty set is empty.")

    iteration_results_dict = OrderedDict()
    iteration_results_dict["lower_bound_list"] = Float64[]
    iteration_results_dict["upper_bound_list"] = Float64[]
    iteration_results_dict["heuristic_upper_bound_list"] = Float64[]
    iteration_results_dict["heuristic_gap_list"] = Float64[]
    iteration_results_dict["heuristic_gap_signed_list"] = Float64[]
    iteration_results_dict["best_observed_adversarial_value_list"] = Float64[]
    iteration_results_dict["observed_violation_signed_list"] = Float64[]
    iteration_results_dict["elapsed_seconds_list"] = Float64[]
    iteration_results_dict["first_stage_decision_list"] = Vector{Vector{Float64}}()
    iteration_results_dict["result_schema_version"] = 3
    iteration_results_dict["uncertainty_semantics"] = OrderedDict(
        "master_problem_uncertainty_mode" => "finite_discrete_scenario_set",
        "master_solver" =>
            master_solver == "exact" ?
            "exact_restricted_master_no_ml" :
            "ml_lagrangian_two_phase_master",
        "master_uses_lambda_rf" => master_solver == "ml_lagrangian",
        "master_uses_score_nn" => master_solver == "ml_lagrangian",
        "master_uses_deepset_subset_verification" => master_solver == "ml_lagrangian",
        "master_initial_pool_source" => master_initial_pool_source,
        "master_seed_pool_available_count" => num_discrete_seed_uncertainties,
        "master_initial_scenario_count" => warm_count,
        "master_adds_polytope_adversarial_scenarios" => true,
        "adversarial_problem_uncertainty_mode" =>
            second_stage_solver == "lp_ascent" ?
            "continuous_budgeted_polytope_deepset_lp_ascent" :
            "continuous_budgeted_polytope_nn_mip",
        "adversarial_uncertainty_set" => "0 <= u_i <= 1; sum(u_i) <= gamma",
        "adversarial_uses_discrete_csv_pool" => false,
        "mp_or_previous_adversarial_scenario_used_only_as_solver_start" => true,
        "adversarial_portfolio_enabled" => lp_portfolio_enabled,
        "adversarial_oracle_certified" => false,
    )

    ap_ctx = nothing
    if second_stage_solver == "nn_mip"
        ap_ctx = init_adversarial_budget_nn_mip_context(
            adversarial_single_env,
            deepset_bundle,
            f,
            p_bar,
            t,
            p_hat,
            C,
            w,
            gamma;
            time_limit_sec = deepset_time_limit_sec,
            verbose = false,
            retry_on_no_solution = deepset_retry_on_no_solution,
            retry_time_limit_sec = deepset_retry_time_limit_sec,
            retry_mip_focus = deepset_retry_mip_focus,
            retry_heuristics = deepset_retry_heuristics,
            mip_relative_gap = deepset_mip_relative_gap,
            mip_absolute_gap = deepset_mip_absolute_gap,
        )
    elseif second_stage_solver == "lp_ascent"
        lp_ascent_ctx !== nothing ||
            error("LP-ascent second-stage solver requested but lp_ascent_ctx is nothing.")
    else
        error("Unsupported second_stage_solver=$(second_stage_solver)")
    end
    last_adversarial_uncertainty = nothing
    adversarial_cache = Dict{String, Any}()
    terminal_second_stage_result = nothing

    while true
        curr_iter += 1
        result_dict = OrderedDict()

        master_solution_list = if master_solver == "exact"
            solve_master_exact_restricted_ccg(
                master_exact_env,
                master_phase1_env,
                instance_size,
                master_uncertainty_dict,
                f,
                p_bar,
                t,
                p_hat,
                C,
                w,
            )
        elseif master_solver == "ml_lagrangian"
            solve_master_accelerated_CCG_with_lagrangian_deepset(
                master_phase1_env,
                master_exact_env,
                instance_size,
                master_uncertainty_dict,
                f,
                p_bar,
                t,
                p_hat,
                C,
                w,
                gamma,
                category,
                lambda_val,
                lambda_multiplier,
                ml_model_score,
                inst_scaler_score,
                uncty_scaler_score,
                out_scaler_score,
                deepset_bundle,
            )
        else
            error("Unsupported master_solver=$(master_solver)")
        end

        master_solution = master_solution_list[end]
        first_stage_decision = master_solution["master_decision_phase1"]
        decision_key = join(Int.(first_stage_decision .>= 0.5), "")
        use_decision_cache =
            second_stage_solver == "nn_mip" || lp_ascent_cache_by_decision
        if use_decision_cache && haskey(adversarial_cache, decision_key)
            second_stage_result = adversarial_cache[decision_key]
            result_dict["adversarial_mip_cached"] = 1
        else
            ap_start_uncertainty = if last_adversarial_uncertainty === nothing
                Float64.(master_solution["selected_uncertainty_phase2"])
            else
                last_adversarial_uncertainty
            end
            ap_start_source =
                last_adversarial_uncertainty === nothing ?
                "selected_discrete_mp_scenario" :
                "previous_continuous_adversarial_solution"
            if second_stage_solver == "nn_mip"
                second_stage_result = solve_adversarial_budget_nn_mip!(
                    ap_ctx,
                    deepset_bundle,
                    first_stage_decision,
                    f,
                    p_bar,
                    t,
                    p_hat,
                    C,
                    w,
                    gamma;
                    warm_start_uncertainty = ap_start_uncertainty,
                )
                second_stage_result["mip_start_source"] = ap_start_source
            else
                initial_uncertainties = Vector{Vector{Float64}}()
                initial_key_set = Set{String}()
                function push_unique_initial_uncertainty!(candidate_uncertainty)
                    candidate = Float64.(candidate_uncertainty)
                    length(candidate) == instance_size || return false
                    key = join(round.(candidate; digits = 8), ",")
                    key in initial_key_set && return false
                    push!(initial_key_set, key)
                    push!(initial_uncertainties, candidate)
                    return true
                end

                push_unique_initial_uncertainty!(ap_start_uncertainty)
                if lp_ascent_use_master_starts && lp_ascent_master_start_limit > 0
                    added_master_starts = 0
                    for master_uncertainty in values(master_uncertainty_dict)
                        added_master_starts >= lp_ascent_master_start_limit && break
                        if push_unique_initial_uncertainty!(master_uncertainty)
                            added_master_starts += 1
                        end
                    end
                end

                lp_ascent_solve_ctx = copy(lp_ascent_ctx)
                lp_ascent_solve_ctx["seed"] =
                    Int(lp_ascent_ctx["seed"]) + curr_iter * lp_ascent_seed_stride
                second_stage_result = solve_adversarial_budget_lp_ascent!(
                    lp_ascent_solve_ctx,
                    deepset_bundle,
                    first_stage_decision,
                    f,
                    p_bar,
                    t,
                    p_hat,
                    C,
                    w,
                    gamma;
                    initial_uncertainties = initial_uncertainties,
                )
                second_stage_result["mip_start_source"] = ap_start_source
            end
            # Do not permanently reuse a time-limited/non-optimal incumbent.
            if use_decision_cache &&
               (second_stage_solver == "lp_ascent" || Bool(second_stage_result["is_optimal"]))
                adversarial_cache[decision_key] = second_stage_result
            end
            result_dict["adversarial_mip_cached"] = 0
        end
        all_adversarial_mips_optimal =
            all_adversarial_mips_optimal && Bool(second_stage_result["is_optimal"])
        previous_adversarial_uncertainty = last_adversarial_uncertainty
        master_iteration_value = Float64(master_solution["objective_value"])
        portfolio_result = nothing
        portfolio_rescue_triggered = false
        portfolio_rescue_used = false
        portfolio_rescue_reason = nothing
        poss_upper_bound = NaN
        if second_stage_solver == "lp_ascent" && lp_portfolio_enabled
            selected_portfolio = select_lp_ascent_portfolio(
                second_stage_result,
                master_uncertainty_dict,
                previous_adversarial_uncertainty,
                Float64(gamma);
                exact_eval_limit = lp_portfolio_exact_eval_limit,
                predicted_top_k = lp_portfolio_predicted_top_k,
                diverse_k = lp_portfolio_diverse_k,
                history_k = lp_portfolio_history_k,
                diversity_threshold = lp_portfolio_diversity_threshold,
                dedup_digits = lp_portfolio_dedup_digits,
            )
            portfolio_result = exact_rerank_lp_ascent_portfolio(
                adversarial_single_env,
                first_stage_decision,
                selected_portfolio,
                exact_candidate_cache,
                instance_size,
                f,
                p_bar,
                t,
                p_hat,
                C,
                w;
                dedup_digits = lp_portfolio_dedup_digits,
            )

            active_keys_for_rescue = Set(
                portfolio_uncertainty_key(u; digits = lp_portfolio_dedup_digits) for
                u in values(master_uncertainty_dict)
            )
            initial_actionable_records = select_actionable_portfolio_records(
                portfolio_result["candidate_results"],
                master_iteration_value,
                heuristic_gap_tolerance,
                active_keys_for_rescue,
                seen_adversarial_uncertainties;
                cut_limit = 1,
                dedup_digits = lp_portfolio_dedup_digits,
            )
            initial_has_actionable_candidate = !isempty(initial_actionable_records)
            remaining_instance_sec =
                instance_time_limit_sec - (time() - instance_started_sec)
            can_use_rescue = adaptive_rescue_available(
                lp_rescue_enabled,
                rescue_uses,
                lp_rescue_max_uses,
                remaining_instance_sec,
                lp_rescue_min_remaining_sec,
            )

            if !initial_has_actionable_candidate && can_use_rescue
                portfolio_rescue_triggered = true
                portfolio_rescue_used = true
                portfolio_rescue_reason = "standard_portfolio_no_actionable_candidate"
                rescue_uses += 1
                rescue_portfolio = select_lp_ascent_portfolio(
                    second_stage_result,
                    master_uncertainty_dict,
                    previous_adversarial_uncertainty,
                    Float64(gamma);
                    exact_eval_limit = lp_rescue_exact_eval_limit,
                    predicted_top_k = lp_rescue_predicted_top_k,
                    diverse_k = lp_rescue_diverse_k,
                    history_k = lp_rescue_history_k,
                    diversity_threshold = lp_portfolio_diversity_threshold,
                    dedup_digits = lp_portfolio_dedup_digits,
                )
                portfolio_result = exact_rerank_lp_ascent_portfolio(
                    adversarial_single_env,
                    first_stage_decision,
                    rescue_portfolio,
                    exact_candidate_cache,
                    instance_size,
                    f,
                    p_bar,
                    t,
                    p_hat,
                    C,
                    w;
                    dedup_digits = lp_portfolio_dedup_digits,
                )
                last_rescue_candidate_count = Int(portfolio_result["candidate_count"])
                last_rescue_exact_gain =
                    Float64(portfolio_result["exact_gain_over_original_winner"])
                last_rescue_exact_evaluation_seconds =
                    Float64(portfolio_result["exact_evaluation_seconds"])
                last_rescue_iteration = curr_iter
                last_rescue_best_candidate_source =
                    String(portfolio_result["best_candidate_source"])
                last_rescue_actionable_candidate_count = length(
                    select_actionable_portfolio_records(
                        portfolio_result["candidate_results"],
                        master_iteration_value,
                        heuristic_gap_tolerance,
                        active_keys_for_rescue,
                        seen_adversarial_uncertainties;
                        cut_limit = lp_rescue_exact_eval_limit,
                        dedup_digits = lp_portfolio_dedup_digits,
                    ),
                )
            elseif !initial_has_actionable_candidate && lp_rescue_enabled
                portfolio_rescue_triggered = true
                portfolio_rescue_reason = rescue_uses >= lp_rescue_max_uses ?
                    "rescue_max_uses_exhausted" : "rescue_insufficient_time_remaining"
            end

            second_stage_result["selected_uncertainty"] =
                copy(Float64.(portfolio_result["selected_uncertainty"]))
            second_stage_result["sum_uncertainty"] =
                sum(second_stage_result["selected_uncertainty"])
            second_stage_result["selected_uncertainty_raw_sum"] =
                second_stage_result["sum_uncertainty"]
            second_stage_result["selected_uncertainty_adjustment_max"] = 0.0
            poss_upper_bound = Float64(portfolio_result["best_exact_objective"])
        else
            poss_upper_bound = Float64(
                solve_fixed_first_stage(
                    adversarial_single_env,
                    first_stage_decision,
                    second_stage_result["selected_uncertainty"],
                    instance_size,
                    f,
                    p_bar,
                    t,
                    p_hat,
                    C,
                    w,
                ),
            )
        end
        last_adversarial_uncertainty = copy(Float64.(second_stage_result["selected_uncertainty"]))
        # Preserve the final iteration's full LP-ascent endpoint set for the
        # post-loop exact audit. The explicit outer binding also avoids relying
        # on Julia loop-scope visibility after a stopping branch.
        terminal_second_stage_result = second_stage_result
        lower_bound = max(lower_bound, master_iteration_value)
        if poss_upper_bound < upper_bound
            upper_bound = poss_upper_bound
            best_observed_first_stage_decision = copy(Float64.(first_stage_decision))
            best_observed_uncertainty = copy(last_adversarial_uncertainty)
        end
        gap_denominator = max(abs(upper_bound), abs(lower_bound), 1e-10)
        heuristic_gap_signed = (upper_bound - lower_bound) / gap_denominator
        heuristic_gap = abs(heuristic_gap_signed)
        observed_violation_denominator =
            max(abs(poss_upper_bound), abs(master_iteration_value), 1e-10)
        observed_violation_signed =
            (poss_upper_bound - master_iteration_value) / observed_violation_denominator
        observed_violation_relative = max(observed_violation_signed, 0.0)
        elapsed_sec = time() - instance_started_sec

        push!(iteration_results_dict["lower_bound_list"], lower_bound)
        push!(iteration_results_dict["upper_bound_list"], upper_bound)
        push!(iteration_results_dict["heuristic_upper_bound_list"], upper_bound)
        push!(iteration_results_dict["heuristic_gap_list"], heuristic_gap)
        push!(iteration_results_dict["heuristic_gap_signed_list"], heuristic_gap_signed)
        push!(iteration_results_dict["best_observed_adversarial_value_list"], upper_bound)
        push!(iteration_results_dict["observed_violation_signed_list"], observed_violation_signed)
        push!(iteration_results_dict["elapsed_seconds_list"], elapsed_sec)
        push!(iteration_results_dict["first_stage_decision_list"], copy(first_stage_decision))

        result_dict["iteration"] = curr_iter
        result_dict["gap"] = heuristic_gap
        result_dict["heuristic_gap"] = heuristic_gap
        result_dict["heuristic_gap_signed"] = heuristic_gap_signed
        result_dict["lower_bound"] = lower_bound
        result_dict["upper_bound"] = upper_bound
        result_dict["heuristic_upper_bound"] = upper_bound
        result_dict["heuristic_bound_inversion"] = upper_bound < lower_bound
        result_dict["result_schema_version"] = 3
        result_dict["restricted_master_lower_bound"] = lower_bound
        result_dict["restricted_master_lower_bound_is_valid"] = master_solver == "exact"
        result_dict["current_observed_adversarial_value"] = poss_upper_bound
        result_dict["best_observed_adversarial_value"] = upper_bound
        result_dict["observed_violation_signed"] = observed_violation_signed
        result_dict["observed_violation_relative"] = observed_violation_relative
        result_dict["adversarial_oracle_certified"] = false
        result_dict["robust_upper_bound"] = nothing
        result_dict["certified_optimality_gap"] = nothing
        result_dict["legacy_upper_bound_deprecated"] = true
        result_dict["elapsed_seconds"] = elapsed_sec
        result_dict["uncertainty_phase1"] = master_solution["selected_uncertainty_phase1"]
        result_dict["uncertainty_phase2"] = master_solution["selected_uncertainty_phase2"]
        result_dict["uncertainty_adversarial"] = second_stage_result["selected_uncertainty"]
        result_dict["first_stage_decision"] = first_stage_decision
        result_dict["best_observed_first_stage_decision"] =
            best_observed_first_stage_decision
        result_dict["best_observed_uncertainty"] = best_observed_uncertainty
        result_dict["master_solver"] = master_solver
        result_dict["adversarial_solver"] = second_stage_solver
        result_dict["adversarial_mip_status"] = second_stage_result["termination_status"]
        result_dict["adversarial_mip_primal_status"] = second_stage_result["primal_status"]
        result_dict["adversarial_mip_retry_used"] = get(second_stage_result, "retry_used", false)
        result_dict["adversarial_mip_objective_scaled"] = second_stage_result["max_objective_value_scaled"]
        result_dict["adversarial_mip_objective"] = second_stage_result["max_objective_value"]
        result_dict["adversarial_direct_weights_objective_scaled"] =
            second_stage_result["direct_weights_objective_scaled"]
        result_dict["adversarial_embedding_validation_abs_diff"] =
            second_stage_result["embedding_validation_abs_diff"]
        result_dict["adversarial_embedding_validation_tolerance"] =
            second_stage_result["embedding_validation_tolerance"]
        result_dict["adversarial_mip_objective_bound"] = second_stage_result["objective_bound"]
        result_dict["adversarial_mip_objective_bound_scaled"] = second_stage_result["objective_bound_scaled"]
        result_dict["adversarial_mip_relative_gap"] = second_stage_result["solver_relative_gap"]
        result_dict["adversarial_mip_solve_seconds"] = second_stage_result["solver_time_seconds"]
        result_dict["adversarial_mip_node_count"] = second_stage_result["solver_node_count"]
        result_dict["adversarial_mip_is_optimal"] = second_stage_result["is_optimal"]
        result_dict["adversarial_mip_solution_quality"] = second_stage_result["solution_quality"]
        if haskey(second_stage_result, "lp_ascent_stats")
            result_dict["adversarial_lp_ascent_stats"] = second_stage_result["lp_ascent_stats"]
        end
        result_dict["adversarial_mip_start_source"] =
            get(second_stage_result, "mip_start_source", "cached_optimal_surrogate_solution")
        result_dict["adversarial_uncertainty_sum"] = second_stage_result["sum_uncertainty"]
        result_dict["adversarial_uncertainty_raw_sum"] =
            second_stage_result["selected_uncertainty_raw_sum"]
        result_dict["adversarial_uncertainty_adjustment_max"] =
            second_stage_result["selected_uncertainty_adjustment_max"]
        result_dict["all_adversarial_mips_optimal"] = all_adversarial_mips_optimal

        if portfolio_result !== nothing
            result_dict["adversarial_portfolio_enabled"] = true
            result_dict["adversarial_portfolio_candidate_count"] =
                portfolio_result["candidate_count"]
            result_dict["adversarial_portfolio_best_candidate_source"] =
                portfolio_result["best_candidate_source"]
            result_dict["adversarial_portfolio_original_winner_exact_objective"] =
                portfolio_result["original_winner_exact_objective"]
            result_dict["adversarial_portfolio_exact_gain_over_original_winner"] =
                portfolio_result["exact_gain_over_original_winner"]
            result_dict["adversarial_portfolio_cache_hits"] = portfolio_result["cache_hits"]
            result_dict["adversarial_portfolio_exact_evaluation_seconds"] =
                portfolio_result["exact_evaluation_seconds"]
            result_dict["adversarial_portfolio_candidates"] =
                portfolio_result["candidate_results"]
        else
            result_dict["adversarial_portfolio_enabled"] = false
        end

        result_dict["lp_rescue_enabled"] = lp_rescue_enabled
        result_dict["lp_rescue_triggered_this_iteration"] = portfolio_rescue_triggered
        result_dict["lp_rescue_used_this_iteration"] = portfolio_rescue_used
        result_dict["lp_rescue_trigger_reason"] = portfolio_rescue_reason
        result_dict["lp_rescue_uses"] = rescue_uses
        result_dict["lp_rescue_max_uses"] = lp_rescue_max_uses
        result_dict["lp_rescue_last_candidate_count"] = last_rescue_candidate_count
        result_dict["lp_rescue_last_exact_gain"] = last_rescue_exact_gain
        result_dict["lp_rescue_last_exact_evaluation_seconds"] =
            last_rescue_exact_evaluation_seconds
        result_dict["lp_rescue_last_iteration"] = last_rescue_iteration
        result_dict["lp_rescue_last_actionable_candidate_count"] =
            last_rescue_actionable_candidate_count
        result_dict["lp_rescue_last_cut_count"] = last_rescue_cut_count
        result_dict["lp_rescue_last_best_candidate_source"] =
            last_rescue_best_candidate_source
        rescue_followup_iterations =
            rescue_uses > 0 ? max(curr_iter - last_rescue_iteration, 0) : 0
        result_dict["lp_rescue_followup_stagnation_enabled"] =
            lp_rescue_followup_stagnation_enabled
        result_dict["lp_rescue_followup_max_iterations"] =
            lp_rescue_followup_max_iterations
        result_dict["lp_rescue_followup_iterations"] = rescue_followup_iterations

        no_heuristic_violation =
            observed_violation_signed <= heuristic_gap_tolerance
        if no_heuristic_violation &&
           (second_stage_solver == "lp_ascent" || Bool(second_stage_result["is_optimal"]))
            result_dict["status"] = "heuristic_stopped"
            result_dict["termination_reason"] = if second_stage_solver == "lp_ascent"
                if portfolio_rescue_used
                    "adaptive_rescue_no_violation_uncertified"
                elseif portfolio_rescue_triggered
                    "no_violation_rescue_unavailable_uncertified"
                else
                    "heuristic_no_violation_found_uncertified"
                end
            else
                "surrogate_oracle_no_violation_uncertified"
            end
            result_dict["converged"] = 0
            result_dict["heuristic_converged"] = 1
            iteration_results_dict["last_iteration_result"] = result_dict
            break
        end

        cut_source_records = if portfolio_result === nothing
            [OrderedDict{String, Any}(
                "uncertainty" => copy(last_adversarial_uncertainty),
                "exact_objective" => poss_upper_bound,
                "source" => "single_surrogate_candidate",
            )]
        else
            portfolio_result["candidate_results"]
        end
        active_master_keys = Set(
            portfolio_uncertainty_key(u; digits = lp_portfolio_dedup_digits) for
            u in values(master_uncertainty_dict)
        )
        cut_limit = portfolio_rescue_used ? lp_rescue_cuts_per_use :
            (lp_portfolio_enabled ? lp_portfolio_cuts_per_iteration : 1)
        new_cut_records = select_actionable_portfolio_records(
            cut_source_records,
            master_iteration_value,
            heuristic_gap_tolerance,
            active_master_keys,
            seen_adversarial_uncertainties;
            cut_limit = cut_limit,
            dedup_digits = lp_portfolio_dedup_digits,
        )
        result_dict["adversarial_portfolio_cut_count"] = length(new_cut_records)
        result_dict["adversarial_portfolio_cut_uncertainties"] =
            [Float64.(record["uncertainty"]) for record in new_cut_records]
        result_dict["adversarial_portfolio_cut_exact_objectives"] =
            [Float64(record["exact_objective"]) for record in new_cut_records]
        if portfolio_rescue_used
            last_rescue_cut_count = length(new_cut_records)
            result_dict["lp_rescue_last_cut_count"] = last_rescue_cut_count
        end

        if isempty(new_cut_records)
            result_dict["status"] = "stalled"
            result_dict["termination_reason"] = portfolio_rescue_used ?
                "adaptive_rescue_no_new_violating_candidate" :
                (portfolio_rescue_triggered ?
                 "no_new_violating_candidate_rescue_unavailable" :
                 "no_new_violating_portfolio_candidate")
            result_dict["converged"] = 0
            result_dict["heuristic_converged"] = 0
            iteration_results_dict["last_iteration_result"] = result_dict
            break
        end

        required_improvement = isfinite(best_heuristic_gap) ?
            max(
                stagnation_abs_improvement,
                stagnation_rel_improvement * max(best_heuristic_gap, 1e-10),
            ) :
            0.0
        if portfolio_rescue_used
            # The accepted rescue cut starts a fresh, bounded follow-up phase.
            best_heuristic_gap = observed_violation_relative
            stagnation_count = 0
            required_improvement = 0.0
        elseif !isfinite(best_heuristic_gap) ||
               best_heuristic_gap - observed_violation_relative > required_improvement
            best_heuristic_gap = observed_violation_relative
            stagnation_count = 0
        else
            stagnation_count += 1
        end
        result_dict["stagnation_count"] = stagnation_count
        result_dict["stagnation_required_improvement"] = required_improvement

        stagnation_threshold_reached =
            stagnation_count >= stagnation_patience && elapsed_sec >= stagnation_min_elapsed_sec
        result_dict["stagnation_threshold_reached"] = stagnation_threshold_reached
        rescue_followup_stop_reason = adaptive_rescue_followup_stop_reason(
            lp_rescue_followup_stagnation_enabled,
            rescue_uses,
            portfolio_rescue_used,
            rescue_followup_iterations,
            lp_rescue_followup_max_iterations,
            stagnation_threshold_reached,
        )
        result_dict["lp_rescue_followup_stop_reason"] = rescue_followup_stop_reason
        result_dict["stagnation_stop_suppressed_for_actionable_portfolio_cuts"] =
            lp_portfolio_enabled &&
            stagnation_threshold_reached &&
            !isempty(new_cut_records) &&
            rescue_followup_stop_reason === nothing
        if rescue_followup_stop_reason !== nothing
            result_dict["status"] = "stalled"
            result_dict["termination_reason"] = rescue_followup_stop_reason
            result_dict["converged"] = 0
            result_dict["heuristic_converged"] = 0
            iteration_results_dict["last_iteration_result"] = result_dict
            break
        elseif !lp_portfolio_enabled && stagnation_threshold_reached
            result_dict["status"] = "stalled"
            result_dict["termination_reason"] = "heuristic_gap_stagnation"
            result_dict["converged"] = 0
            result_dict["heuristic_converged"] = 0
            iteration_results_dict["last_iteration_result"] = result_dict
            break
        end

        if elapsed_sec >= instance_time_limit_sec
            result_dict["status"] = "stopped"
            result_dict["termination_reason"] = "instance_time_limit"
            result_dict["converged"] = 0
            result_dict["heuristic_converged"] = 0
            iteration_results_dict["last_iteration_result"] = result_dict
            break
        end

        if curr_iter >= max_ccg_iterations
            result_dict["status"] = "stopped"
            result_dict["termination_reason"] = "maximum_iterations"
            result_dict["converged"] = 0
            result_dict["heuristic_converged"] = 0
            iteration_results_dict["last_iteration_result"] = result_dict
            break
        end

        for candidate_record in new_cut_records
            candidate_uncertainty = Float64.(candidate_record["uncertainty"])
            uncertainty_key = portfolio_uncertainty_key(
                candidate_uncertainty;
                digits = lp_portfolio_dedup_digits,
            )
            next_master_key = isempty(master_uncertainty_dict) ? 1 : maximum(keys(master_uncertainty_dict)) + 1
            master_uncertainty_dict[next_master_key] = candidate_uncertainty
            push!(seen_adversarial_uncertainties, uncertainty_key)
        end
    end

    if lp_terminal_audit_enabled
        second_stage_solver == "lp_ascent" ||
            error("Terminal audit requires the LP-ascent adversarial solver.")
        haskey(iteration_results_dict, "last_iteration_result") ||
            error("Terminal audit requires a completed CCG iteration.")
        terminal_second_stage_result !== nothing ||
            error("Terminal audit is missing the final LP-ascent result.")

        terminal_result = iteration_results_dict["last_iteration_result"]
        terminal_first_stage_decision =
            copy(Float64.(terminal_result["first_stage_decision"]))
        terminal_portfolio = select_lp_ascent_portfolio(
            terminal_second_stage_result,
            master_uncertainty_dict,
            last_adversarial_uncertainty,
            Float64(gamma);
            exact_eval_limit = lp_terminal_audit_exact_eval_limit,
            predicted_top_k = lp_terminal_audit_predicted_top_k,
            diverse_k = lp_terminal_audit_diverse_k,
            history_k = lp_terminal_audit_history_k,
            diversity_threshold = lp_portfolio_diversity_threshold,
            dedup_digits = lp_portfolio_dedup_digits,
        )
        terminal_audit_result = exact_rerank_lp_ascent_portfolio(
            adversarial_single_env,
            terminal_first_stage_decision,
            terminal_portfolio,
            exact_candidate_cache,
            instance_size,
            f,
            p_bar,
            t,
            p_hat,
            C,
            w;
            dedup_digits = lp_portfolio_dedup_digits,
        )
        selection_fields = build_terminal_audit_selection(
            terminal_first_stage_decision,
            terminal_audit_result;
            historical_minimum_objective =
                Float64(terminal_result["best_observed_adversarial_value"]),
            current_portfolio_objective =
                Float64(terminal_result["current_observed_adversarial_value"]),
            restricted_master_value = Float64(terminal_result["lower_bound"]),
            top_candidate_limit = lp_terminal_audit_top_candidate_limit,
        )
        for (field, value) in selection_fields
            terminal_result[field] = value
        end
        terminal_result["result_schema_version"] = 3
        iteration_results_dict["last_iteration_result"] = terminal_result
        iteration_results_dict["solution_selection_policy"] =
            terminal_result["solution_selection_policy"]
        iteration_results_dict["recommended_objective_field"] =
            terminal_result["recommended_objective_field"]
        iteration_results_dict["selected_candidate_objective"] =
            terminal_result["selected_candidate_objective"]
        iteration_results_dict["selected_candidate_first_stage_decision"] =
            terminal_result["selected_candidate_first_stage_decision"]
    else
        terminal_result = iteration_results_dict["last_iteration_result"]
        terminal_result["solution_selection_policy"] =
            "legacy_historical_minimum_uncertified"
        terminal_result["recommended_objective_field"] =
            "best_observed_adversarial_value"
        iteration_results_dict["last_iteration_result"] = terminal_result
    end
    return iteration_results_dict
end

############################### data and model loading #####################################
results_path = resolve_project_path(results_path_override, joinpath(working_dir, "results", "aro"))
mkpath(results_path)
log_file_path = init_run_logger(results_path)
atexit(close_run_logger)
logmsg("Run log file: $log_file_path")
logmsg("Active Julia project: $(Base.active_project())")
logmsg("JULIA_PYTHONCALL_EXE=$(get(ENV, "JULIA_PYTHONCALL_EXE", "<not set>"))")
logmsg("JULIA_CONDAPKG_BACKEND=$(get(ENV, "JULIA_CONDAPKG_BACKEND", "<default>"))")
logmsg("MIPAP_MASTER_SOLVER=$(master_solver)")
logmsg("MIPAP_SECOND_STAGE_SOLVER=$(second_stage_solver)")
logmsg("MIPAP_DEEPSET_MIP_TIME_LIMIT_SEC=$(deepset_mip_time_limit_sec)")
logmsg("MIPAP_RETRY_NNMILP_ON_NO_SOLUTION=$(deepset_mip_retry_on_no_solution)")
logmsg("MIPAP_RETRY_NNMILP_TIME_LIMIT_SEC=$(deepset_mip_retry_time_limit_sec)")
logmsg("MIPAP_RETRY_NNMILP_MIP_FOCUS=$(deepset_mip_retry_mip_focus)")
logmsg("MIPAP_RETRY_NNMILP_HEURISTICS=$(deepset_mip_retry_heuristics)")
logmsg("MIPAP_RETRY_NNMILP_START_NODE_LIMIT=$(deepset_mip_retry_start_node_limit)")
logmsg("MIPAP_RETRY_NNMILP_NOREL_HEUR_TIME_SEC=$(deepset_mip_retry_norel_heur_time_sec)")
logmsg("MIPAP_DEEPSET_MIP_REL_GAP=$(deepset_mip_relative_gap)")
logmsg("MIPAP_DEEPSET_MIP_ABS_GAP=$(deepset_mip_absolute_gap)")
logmsg("MIPAP_LP_ASCENT_NUM_RESTARTS=$(lp_ascent_num_restarts)")
logmsg("MIPAP_LP_ASCENT_MAX_ITER=$(lp_ascent_max_iter)")
logmsg("MIPAP_LP_ASCENT_TOL_IMPROVE=$(lp_ascent_tol_improve)")
logmsg("MIPAP_LP_ASCENT_STEP_TOL=$(lp_ascent_step_tol)")
logmsg("MIPAP_LP_ASCENT_SEED=$(lp_ascent_seed)")
logmsg("MIPAP_LP_ASCENT_STEP_SIZES=$(join(lp_ascent_step_sizes, ","))")
logmsg("MIPAP_LP_ASCENT_USE_MASTER_STARTS=$(lp_ascent_use_master_starts)")
logmsg("MIPAP_LP_ASCENT_MASTER_START_LIMIT=$(lp_ascent_master_start_limit)")
logmsg("MIPAP_LP_ASCENT_CACHE_BY_DECISION=$(lp_ascent_cache_by_decision)")
logmsg("MIPAP_LP_ASCENT_SEED_STRIDE=$(lp_ascent_seed_stride)")
logmsg("MIPAP_LP_PORTFOLIO_ENABLED=$(lp_portfolio_enabled)")
if lp_portfolio_enabled
    logmsg("MIPAP_LP_PORTFOLIO_EXACT_EVAL_LIMIT=$(lp_portfolio_exact_eval_limit)")
    logmsg("MIPAP_LP_PORTFOLIO_PREDICTED_TOP_K=$(lp_portfolio_predicted_top_k)")
    logmsg("MIPAP_LP_PORTFOLIO_DIVERSE_K=$(lp_portfolio_diverse_k)")
    logmsg("MIPAP_LP_PORTFOLIO_HISTORY_K=$(lp_portfolio_history_k)")
    logmsg("MIPAP_LP_PORTFOLIO_DIVERSITY_THRESHOLD=$(lp_portfolio_diversity_threshold)")
    logmsg("MIPAP_LP_PORTFOLIO_CUTS_PER_ITERATION=$(lp_portfolio_cuts_per_iteration)")
    logmsg("MIPAP_LP_PORTFOLIO_DEDUP_DIGITS=$(lp_portfolio_dedup_digits)")
    logmsg("MIPAP_LP_RESCUE_ENABLED=$(lp_rescue_enabled)")
    if lp_rescue_enabled
        logmsg("MIPAP_LP_RESCUE_MAX_USES=$(lp_rescue_max_uses)")
        logmsg("MIPAP_LP_RESCUE_EXACT_EVAL_LIMIT=$(lp_rescue_exact_eval_limit)")
        logmsg("MIPAP_LP_RESCUE_PREDICTED_TOP_K=$(lp_rescue_predicted_top_k)")
        logmsg("MIPAP_LP_RESCUE_DIVERSE_K=$(lp_rescue_diverse_k)")
        logmsg("MIPAP_LP_RESCUE_HISTORY_K=$(lp_rescue_history_k)")
        logmsg("MIPAP_LP_RESCUE_CUTS_PER_USE=$(lp_rescue_cuts_per_use)")
        logmsg("MIPAP_LP_RESCUE_MIN_REMAINING_SEC=$(lp_rescue_min_remaining_sec)")
        logmsg(
            "MIPAP_LP_RESCUE_FOLLOWUP_STAGNATION_ENABLED=" *
            string(lp_rescue_followup_stagnation_enabled),
        )
        logmsg(
            "MIPAP_LP_RESCUE_FOLLOWUP_MAX_ITERATIONS=" *
            string(lp_rescue_followup_max_iterations),
        )
    end
end
logmsg("MIPAP_LP_TERMINAL_AUDIT_ENABLED=$(lp_terminal_audit_enabled)")
if lp_terminal_audit_enabled
    logmsg("MIPAP_LP_TERMINAL_AUDIT_EXACT_EVAL_LIMIT=$(lp_terminal_audit_exact_eval_limit)")
    logmsg("MIPAP_LP_TERMINAL_AUDIT_PREDICTED_TOP_K=$(lp_terminal_audit_predicted_top_k)")
    logmsg("MIPAP_LP_TERMINAL_AUDIT_DIVERSE_K=$(lp_terminal_audit_diverse_k)")
    logmsg("MIPAP_LP_TERMINAL_AUDIT_HISTORY_K=$(lp_terminal_audit_history_k)")
    logmsg("MIPAP_LP_TERMINAL_AUDIT_TOP_CANDIDATE_LIMIT=$(lp_terminal_audit_top_candidate_limit)")
end
logmsg("MIPAP_INSTANCE_TIME_LIMIT_SEC=$(instance_time_limit_sec)")
logmsg(
    "MIPAP_EXPECTED_INSTANCE_COUNT=" *
    (expected_instance_count == 0 ? "<not enforced>" : string(expected_instance_count)),
)
logmsg(
    "MIPAP_INSTANCE_TIME_LIMIT_BY_SIZE_SEC=$(get(ENV, "MIPAP_INSTANCE_TIME_LIMIT_BY_SIZE_SEC", "<not set>"))",
)
logmsg(
    "MIPAP_INSTANCE_TIME_LIMIT_SIZE_MULTIPLIER_SEC=" *
    "$(get(ENV, "MIPAP_INSTANCE_TIME_LIMIT_SIZE_MULTIPLIER_SEC", "<not set>"))",
)
logmsg("MIPAP_MAX_CCG_ITERATIONS=$(max_ccg_iterations)")
logmsg("MIPAP_HEURISTIC_GAP_TOL=$(heuristic_gap_tolerance)")
logmsg("MIPAP_STAGNATION_PATIENCE=$(stagnation_patience)")
logmsg("MIPAP_STAGNATION_MIN_ELAPSED_SEC=$(stagnation_min_elapsed_sec)")
logmsg("MIPAP_STAGNATION_ABS_IMPROVEMENT=$(stagnation_abs_improvement)")
logmsg("MIPAP_STAGNATION_REL_IMPROVEMENT=$(stagnation_rel_improvement)")
logmsg("MIPAP_MAX_NORMALIZED_EXTRAPOLATION=$(max_normalized_extrapolation)")
logmsg("MIPAP_STRICT_CONSISTENT_MODEL_DATA=$(strict_consistent_model_data)")
logmsg("MIPAP_WARM_START_NUM=$(warm_start_num)")
logmsg("MIPAP_INSTANCE_LIMIT=$(instance_limit == 0 ? "all" : instance_limit)")
logmsg("MIPAP_PREFLIGHT_ONLY=$(preflight_only)")
logmsg("MIPAP_USE_CONSISTENT_WARM_START=$(use_consistent_warm_start)")
logmsg("MIPAP_STRICT_CONSISTENT_WARM_START=$(strict_consistent_warm_start)")
if use_consistent_warm_start
    logmsg("Consistent warm-start data root: $(consistent_warm_data_root)")
    logmsg("MIPAP_CONSISTENT_WARM_POOL_LIMIT=$(consistent_warm_start_pool_limit)")
end

file_path = resolve_project_path(
    instances_path_override,
    joinpath(working_dir, "data", "benchmark_instances", "instances_for_bnp_testing.json"),
)
isfile(file_path) || error("The file $file_path does not exist.")
instances = JSON.parsefile(file_path)
instances = convert_and_sort_dict(instances)

target_missing_csv_env = get(ENV, "MIPAP_TARGET_MISSING_CSV", "")
target_instance_keys_by_lambda, target_missing_csv_path =
    load_target_instance_keys_by_lambda_from_csv(target_missing_csv_env)
if !isempty(target_instance_keys_by_lambda)
    total_targeted = sum(length(v) for v in values(target_instance_keys_by_lambda))
    logmsg("Loaded targeted rerun keys from CSV: $target_missing_csv_path")
    logmsg("Targeted missing keys across lambdas: $total_targeted")
end

instance_sizes = parse_int_csv_env("MIPAP_INSTANCE_SIZES", [20, 30, 40, 50, 60, 70, 80])
logmsg("MIPAP_INSTANCE_SIZES=$(join(instance_sizes, ","))")
requested_instance_sizes = Set(instance_sizes)
instances = OrderedDict(
    key => value for (key, value) in instances if Int(key[1]) in requested_instance_sizes
)
isempty(instances) && error("No benchmark instances match MIPAP_INSTANCE_SIZES=$(instance_sizes).")
if expected_instance_count > 0 && length(instances) != expected_instance_count
    error(
        "Filtered benchmark instance count mismatch: expected $(expected_instance_count), " *
        "found $(length(instances)) for sizes $(instance_sizes).",
    )
end
logmsg("Filtered benchmark instances to requested sizes: $(length(instances))")
instance_time_limit_by_size_sec =
    build_instance_time_limit_by_size(instance_sizes, instance_time_limit_sec)
logmsg(
    "Resolved ARO instance time limits by size: " *
    format_time_limit_map(instance_time_limit_by_size_sec),
)
validate_consistent_data_root(consistent_warm_data_root, instance_sizes)

## lambda models
lambda_vals = OrderedDict()
if master_solver == "ml_lagrangian"
    lambda_models_dir = resolve_project_path(
        lambda_models_dir_override,
        "",
    )
    logmsg("Lambda model directory: $(lambda_models_dir)")
    for i in instance_sizes
        model_path = joinpath(lambda_models_dir, "lambda_R_models_size_$(i).bson")
        isfile(model_path) || error("The file $model_path does not exist.")
        lambda_models, lambda_feat_order = load_lambda_bson(model_path)
        lambda_vals[i] = (lambda_models, lambda_feat_order)
        logmsg("Loaded lambda models for instance size $i")
    end
else
    logmsg("Exact-master mode: skipping lambda RF loading.")
end

## score model artifacts for lagrangian term
ml_score_artifacts = OrderedDict()
if master_solver == "ml_lagrangian"
    score_models_root = resolve_project_path(
        score_models_root_override,
        "",
    )
    logmsg("Score model root: $(score_models_root)")
    for i in instance_sizes
        score_experiment_path = joinpath(
            score_models_root,
            "size_$(i)",
            "exp_bnp",
        )
        score_model_path_ml = joinpath(score_experiment_path, "model.onnx")
        score_output_scaler_path = joinpath(score_experiment_path, "output_scale.pkl")
        score_instance_scaler_path = joinpath(score_experiment_path, "instance_scaler.pkl")
        score_uncertainty_scaler_path = joinpath(score_experiment_path, "uncertainty_scaler.pkl")
        score_config_path = joinpath(score_experiment_path, "config.json")
        for required_path in (
            score_model_path_ml,
            score_output_scaler_path,
            score_instance_scaler_path,
            score_uncertainty_scaler_path,
            score_config_path,
        )
            isfile(required_path) || error("Missing score artifact file: $required_path")
        end
        score_cfg = JSON.parsefile(score_config_path)
        string(get(score_cfg, "model_family", "")) == "master_scenario_severity_scorer" ||
            error("Score artifact is not a master_scenario_severity_scorer: $score_config_path")
        string(get(score_cfg, "target_column", "")) == "second_stage_obj" ||
            error(
                "Standalone experiment requires score artifacts trained on second_stage_obj only. " *
                "Found target_column=$(get(score_cfg, "target_column", "<missing>")) in $score_config_path",
            )

        ml_score_artifacts[i] = Dict(
            "ml_model" => ORT.load_inference(score_model_path_ml),
            "output_scaler" => joblib.load(score_output_scaler_path),
            "instance_scaler" => joblib.load(score_instance_scaler_path),
            "uncertainty_scaler" => joblib.load(score_uncertainty_scaler_path),
        )
        logmsg("Loaded score artifacts for instance size $i")
    end
else
    logmsg("Exact-master mode: skipping master scoring NN loading.")
end

master_artifact_sha256_by_size = OrderedDict{String, Any}()
if master_solver == "ml_lagrangian"
    for i in instance_sizes
        score_experiment_path = joinpath(score_models_root, "size_$(i)", "exp_bnp")
        master_artifact_sha256_by_size[string(i)] = OrderedDict(
            "lambda_R_models.bson" =>
                file_sha256(joinpath(lambda_models_dir, "lambda_R_models_size_$(i).bson")),
            "score_model.onnx" =>
                file_sha256(joinpath(score_experiment_path, "model.onnx")),
            "score_config.json" =>
                file_sha256(joinpath(score_experiment_path, "config.json")),
            "score_instance_scaler.pkl" =>
                file_sha256(joinpath(score_experiment_path, "instance_scaler.pkl")),
            "score_uncertainty_scaler.pkl" =>
                file_sha256(joinpath(score_experiment_path, "uncertainty_scaler.pkl")),
            "score_output_scaler.pkl" =>
                file_sha256(joinpath(score_experiment_path, "output_scale.pkl")),
        )
    end
end

## deepset artifacts for NN-MILP adversarial solve
deepset_root = joinpath(
    working_dir,
    "artifacts",
    "second_stage_deepset",
    deepset_experiment_group,
)
deepset_exp_dir =
    resolve_deepset_experiment_dir(deepset_root, deepset_experiment_dir_override, instance_sizes)
logmsg("DeepSet experiment group: $deepset_experiment_group")
logmsg("MIPAP_ALLOW_REQUIRES_NEW_MILP_HARDCODE=$(deepset_allow_requires_new_milp_hardcode)")
logmsg("Using DeepSet experiment directory: $deepset_exp_dir")
deepset_artifacts = load_deepset_artifacts_map(
    instance_sizes,
    deepset_exp_dir;
    allow_requires_new_milp_hardcode = deepset_allow_requires_new_milp_hardcode,
    expected_data_root = consistent_warm_data_root,
    strict_consistent_data = strict_consistent_model_data,
)
lp_ascent_contexts = Dict{Int, Dict{String, Any}}()
if second_stage_solver == "lp_ascent"
    for sz in instance_sizes
        lp_ascent_contexts[sz] = build_lp_ascent_context_from_bundle(
            deepset_artifacts[sz];
            num_restarts = lp_ascent_num_restarts,
            max_iter = lp_ascent_max_iter,
            tol_improve = lp_ascent_tol_improve,
            step_tol = lp_ascent_step_tol,
            step_sizes = lp_ascent_step_sizes,
            seed = lp_ascent_seed + sz,
        )
        logmsg("Loaded DeepSet LP-ascent context for instance size $sz")
    end
end
onnx_weight_equivalence_report = validate_onnx_weight_equivalence!(instances, deepset_artifacts)
logmsg("Validated ONNX against strict best_model.pth weights for all sizes.")
distribution_coverage_report, observed_max_normalized_extrapolation =
    audit_benchmark_distribution_coverage(instances, deepset_artifacts)
logmsg(
    "Benchmark-vs-training scaler coverage audit: max_normalized_extrapolation=" *
    string(observed_max_normalized_extrapolation),
)
for (sz, size_report) in distribution_coverage_report
    if !isempty(size_report)
        logmsg("WARN: benchmark features outside training scaler range for size $sz: $(collect(keys(size_report)))")
    end
end
if strict_consistent_model_data &&
   observed_max_normalized_extrapolation > max_normalized_extrapolation
    error(
        "Benchmark/model distribution mismatch exceeds MIPAP_MAX_NORMALIZED_EXTRAPOLATION: " *
        "observed=$(observed_max_normalized_extrapolation), allowed=$(max_normalized_extrapolation)",
    )
end
model_hash_parts = String[
    deepset_artifacts[sz]["artifact_sha256"]["best_model.pth"] for sz in instance_sizes
]
if master_solver == "ml_lagrangian"
    for sz in instance_sizes
        append!(
            model_hash_parts,
            String.(collect(values(master_artifact_sha256_by_size[string(sz)]))),
        )
    end
end
model_hash_material = join(model_hash_parts, "|")
model_fingerprint = bytes2hex(SHA.sha256(codeunits(model_hash_material)))[1:12]
run_tag_base =
    isempty(run_tag_override) ?
    "$(basename(deepset_exp_dir))_$(model_fingerprint)" :
    "$(run_tag_override)_$(model_fingerprint)"
if second_stage_solver == "lp_ascent" && !occursin("lp_ascent", lowercase(run_tag_base))
    run_tag_base = "lp_ascent_$(run_tag_base)"
end
if master_solver == "exact" && !occursin("exact_master", lowercase(run_tag_base))
    run_tag_base = "exact_master_$(run_tag_base)"
end
run_tag = sanitize_run_component(
    run_tag_base,
)
logmsg("Model fingerprint: $model_fingerprint")
logmsg("Indexed run tag: $run_tag")

run_settings = OrderedDict{String, Any}(
    "master_solver" => master_solver,
    "deepset_mip_time_limit_sec" => deepset_mip_time_limit_sec,
    "deepset_mip_relative_gap" => deepset_mip_relative_gap,
    "deepset_mip_absolute_gap" => deepset_mip_absolute_gap,
    "warm_start_num" => warm_start_num,
    "instance_time_limit_sec" => instance_time_limit_sec,
    "instance_time_limit_by_size_sec" =>
        ordered_time_limit_map(instance_time_limit_by_size_sec),
    "max_ccg_iterations" => max_ccg_iterations,
    "heuristic_gap_tolerance" => heuristic_gap_tolerance,
    "stagnation_patience" => stagnation_patience,
    "stagnation_min_elapsed_sec" => stagnation_min_elapsed_sec,
    "stagnation_abs_improvement" => stagnation_abs_improvement,
    "stagnation_rel_improvement" => stagnation_rel_improvement,
    "max_normalized_extrapolation" => max_normalized_extrapolation,
    "observed_max_normalized_extrapolation" => observed_max_normalized_extrapolation,
)
if second_stage_solver == "lp_ascent"
    run_settings["second_stage_solver"] = second_stage_solver
    run_settings["lp_ascent_num_restarts"] = lp_ascent_num_restarts
    run_settings["lp_ascent_max_iter"] = lp_ascent_max_iter
    run_settings["lp_ascent_tol_improve"] = lp_ascent_tol_improve
    run_settings["lp_ascent_step_tol"] = lp_ascent_step_tol
    run_settings["lp_ascent_seed"] = lp_ascent_seed
    run_settings["lp_ascent_step_sizes"] = lp_ascent_step_sizes
    run_settings["lp_ascent_use_master_starts"] = lp_ascent_use_master_starts
    run_settings["lp_ascent_master_start_limit"] = lp_ascent_master_start_limit
    run_settings["lp_ascent_cache_by_decision"] = lp_ascent_cache_by_decision
    run_settings["lp_ascent_seed_stride"] = lp_ascent_seed_stride
    run_settings["lp_portfolio_enabled"] = lp_portfolio_enabled
    if lp_portfolio_enabled
        run_settings["result_schema_version"] = 3
        run_settings["requested_instance_sizes"] = instance_sizes
        run_settings["expected_instance_count"] = expected_instance_count
        run_settings["lp_portfolio_exact_eval_limit"] = lp_portfolio_exact_eval_limit
        run_settings["lp_portfolio_predicted_top_k"] = lp_portfolio_predicted_top_k
        run_settings["lp_portfolio_diverse_k"] = lp_portfolio_diverse_k
        run_settings["lp_portfolio_history_k"] = lp_portfolio_history_k
        run_settings["lp_portfolio_diversity_threshold"] =
            lp_portfolio_diversity_threshold
        run_settings["lp_portfolio_cuts_per_iteration"] =
            lp_portfolio_cuts_per_iteration
        run_settings["lp_portfolio_dedup_digits"] = lp_portfolio_dedup_digits
        run_settings["lp_rescue_enabled"] = lp_rescue_enabled
        if lp_rescue_enabled
            run_settings["lp_rescue_max_uses"] = lp_rescue_max_uses
            run_settings["lp_rescue_exact_eval_limit"] = lp_rescue_exact_eval_limit
            run_settings["lp_rescue_predicted_top_k"] = lp_rescue_predicted_top_k
            run_settings["lp_rescue_diverse_k"] = lp_rescue_diverse_k
            run_settings["lp_rescue_history_k"] = lp_rescue_history_k
            run_settings["lp_rescue_cuts_per_use"] = lp_rescue_cuts_per_use
            run_settings["lp_rescue_min_remaining_sec"] = lp_rescue_min_remaining_sec
            run_settings["lp_rescue_followup_stagnation_enabled"] =
                lp_rescue_followup_stagnation_enabled
            run_settings["lp_rescue_followup_max_iterations"] =
                lp_rescue_followup_max_iterations
        end
        run_settings["lp_terminal_audit_enabled"] = lp_terminal_audit_enabled
        if lp_terminal_audit_enabled
            run_settings["lp_terminal_audit_exact_eval_limit"] =
                lp_terminal_audit_exact_eval_limit
            run_settings["lp_terminal_audit_predicted_top_k"] =
                lp_terminal_audit_predicted_top_k
            run_settings["lp_terminal_audit_diverse_k"] =
                lp_terminal_audit_diverse_k
            run_settings["lp_terminal_audit_history_k"] =
                lp_terminal_audit_history_k
            run_settings["lp_terminal_audit_top_candidate_limit"] =
                lp_terminal_audit_top_candidate_limit
            run_settings["solution_selection_policy"] =
                "terminal_incumbent_broad_exact_rerank"
        end
    end
end
run_manifest = OrderedDict(
    "created_at" => string(Dates.now()),
    "run_tag" => run_tag,
    "model_fingerprint" => model_fingerprint,
    "deepset_experiment_dir" => deepset_exp_dir,
    "lambda_models_dir" =>
        (master_solver == "ml_lagrangian" ? lambda_models_dir : nothing),
    "score_models_root" =>
        (master_solver == "ml_lagrangian" ? score_models_root : nothing),
    "consistent_data_root" => consistent_warm_data_root,
    "strict_consistent_model_data" => strict_consistent_model_data,
    "settings" => run_settings,
    "execution_controls" => OrderedDict(
        "instance_limit" => instance_limit,
        "target_lambdas" => lambda_multiplier_list,
        "preflight_only" => preflight_only,
    ),
    "benchmark_distribution_coverage" => distribution_coverage_report,
    "artifact_sha256_by_size" => OrderedDict(
        string(sz) => deepset_artifacts[sz]["artifact_sha256"] for sz in instance_sizes
    ),
    "master_artifact_sha256_by_size" => master_artifact_sha256_by_size,
    "onnx_weight_equivalence" => onnx_weight_equivalence_report,
)
manifest_prefix = preflight_only ? "mipap_preflight_manifest" : "mipap_run_manifest"
manifest_path = joinpath(results_path, "$(manifest_prefix)_$(run_tag).json")
if isfile(manifest_path)
    if !resume_existing
        error(
            "Run manifest already exists and MIPAP_RESUME_EXISTING=false. " *
            "Choose a new MIPAP_RUN_TAG to avoid overwriting: $manifest_path",
        )
    end
    existing_manifest = JSON.parsefile(manifest_path)
    string(get(existing_manifest, "model_fingerprint", "")) == model_fingerprint ||
        error("Existing run manifest model fingerprint does not match: $manifest_path")
    existing_settings = get(existing_manifest, "settings", Dict())
    for (key, expected_value) in run_settings
        haskey(existing_settings, key) ||
            error("Existing run manifest is missing setting '$key': $manifest_path")
        existing_settings[key] == expected_value ||
            error(
                "Cannot resume with changed setting '$key': existing=$(existing_settings[key]), " *
                "requested=$expected_value",
            )
    end
else
    save_json(manifest_path, run_manifest)
end
consistent_warm_start_cache =
    Dict{Tuple{Int, Symbol, Float64}, Tuple{Vector{Vector{Float64}}, String}}()
validated_discrete_master_pool_sources = Set{String}()

############################################################################################
if preflight_only
    logmsg("Preflight completed successfully; MIPAP_PREFLIGHT_ONLY=true, so no instances were solved.")
    close_run_logger()
    exit(0)
end

master_phase1_env = Gurobi.Env()
master_exact_env = Gurobi.Env()
adversarial_single_env = Gurobi.Env()
ap_output_label = if second_stage_solver == "lp_ascent"
    lp_portfolio_enabled ? "lpPortfolioAP" : "lpAscentAP"
else
    "mipAP"
end
problem_output_label =
    master_solver == "exact" ?
    "exactMaster_budget_$(ap_output_label)" :
    "lagrangian_budget_$(ap_output_label)"

for lambda_multiplier in lambda_multiplier_list
    logmsg("=====================================================")
    logmsg("STARTING RUN WITH LAMBDA_MULTIPLIER = $(lambda_multiplier)")
    logmsg("=====================================================")

    json_results_path = joinpath(
        results_path,
        "bnp_comparison_$(problem_output_label)_results_$(run_tag)_lambdamultiplier_$(lambda_multiplier).json",
    )
    json_times_path = joinpath(
        results_path,
        "bnp_comparison_$(problem_output_label)_times_$(run_tag)_lambdamultiplier_$(lambda_multiplier).json",
    )
    if !resume_existing && (isfile(json_results_path) || isfile(json_times_path))
        error(
            "Output files already exist and MIPAP_RESUME_EXISTING=false. " *
            "Choose a new MIPAP_RUN_TAG to avoid overwriting.",
        )
    end

    final_results = resume_existing ? load_tuple_key_dict(json_results_path) : OrderedDict()
    final_times = resume_existing ? load_tuple_key_dict(json_times_path) : OrderedDict()

    saved_result_complete(key) =
        haskey(final_results, key) &&
        !(final_results[key] isa AbstractDict && get(final_results[key], "status", "") == "error")
    total_instances = length(instances)
    completed_instances = count(saved_result_complete, keys(instances))
    pending_instance_keys = [
        k for k in sort(collect(keys(instances))) if !saved_result_complete(k)
    ]

    if haskey(target_instance_keys_by_lambda, lambda_multiplier)
        target_keys = target_instance_keys_by_lambda[lambda_multiplier]
        pending_instance_keys = [
            k for k in pending_instance_keys
            if string(k) in target_keys
        ]
        logmsg("Applying targeted filter for lambda=$(lambda_multiplier): $(length(target_keys)) requested keys")
    elseif !isempty(target_instance_keys_by_lambda)
        pending_instance_keys = []
        logmsg("No targeted keys provided for lambda=$(lambda_multiplier); skipping this lambda")
    end
    if instance_limit > 0 && length(pending_instance_keys) > instance_limit
        pending_instance_keys = pending_instance_keys[1:instance_limit]
        logmsg("Applied MIPAP_INSTANCE_LIMIT=$(instance_limit)")
    end

    logmsg("Instances total: $total_instances | already completed for this lambda: $completed_instances")
    logmsg("Pending instances to run (missing in results JSON): $(length(pending_instance_keys))")

    for instance_key in pending_instance_keys
        instance_data = instances[instance_key]
        instance_size, category, _, _, _ = instance_key

        logmsg("Processing instance: $instance_key for lambda_multiplier: $lambda_multiplier")

        budget_g = Float64(instance_data["budget_uncertainity_parameter"])
        f_g = Float64.(instance_data["f"])
        C_g = Float64(instance_data["C"])
        p_bar_g = Float64.(instance_data["p_bar"])
        t_g = Float64.(instance_data["t"])
        p_hat_g = Float64.(instance_data["p_hat"])
        w_g = Float64.(instance_data["w"])

        lambda_val = NaN
        ml_model_score = nothing
        out_scaler_score = nothing
        inst_scaler_score = nothing
        uncert_scaler_score = nothing
        if master_solver == "ml_lagrangian"
            lambda_model, lambda_feat_order = lambda_vals[instance_size]
            lambda_val = predict_lambda(
                lambda_model,
                lambda_feat_order,
                f_g,
                p_bar_g,
                t_g,
                p_hat_g,
                C_g,
                budget_g,
                w_g;
                instance_size = instance_size,
                category = category,
            )
            logmsg("Predicted lambda for instance $instance_key: $lambda_val")

            ml_model_score = ml_score_artifacts[instance_size]["ml_model"]
            out_scaler_score = ml_score_artifacts[instance_size]["output_scaler"]
            inst_scaler_score = ml_score_artifacts[instance_size]["instance_scaler"]
            uncert_scaler_score = ml_score_artifacts[instance_size]["uncertainty_scaler"]
        else
            logmsg("Exact-master mode for instance $instance_key: lambda RF and score NN are disabled.")
        end

        deepset_bundle = deepset_artifacts[instance_size]
        lp_ascent_ctx =
            second_stage_solver == "lp_ascent" ? lp_ascent_contexts[instance_size] : nothing
        warm_start_uncertainties = nothing
        master_initial_pool_source = ""
        if use_consistent_warm_start
            cache_key = (instance_size, category, budget_g)
            if haskey(consistent_warm_start_cache, cache_key)
                warm_start_uncertainties, master_initial_pool_source =
                    consistent_warm_start_cache[cache_key]
            else
                try
                    pool, selected_run = load_consistent_warm_start_uncertainties(
                        consistent_warm_data_root,
                        instance_size,
                        category,
                        budget_g;
                        max_count = consistent_warm_start_pool_limit,
                    )
                    master_initial_pool_source = "consistent_training_csv:$selected_run"
                    consistent_warm_start_cache[cache_key] = (pool, master_initial_pool_source)
                    warm_start_uncertainties = pool
                    logmsg(
                        "Loaded consistent warm-start pool for $(cache_key): count=$(length(pool)) from $(selected_run)",
                    )
                catch e
                    if strict_consistent_warm_start
                        rethrow(e)
                    else
                        logmsg(
                            "WARN: consistent warm-start pool unavailable for $(cache_key): $(sprint(showerror, e)); " *
                            "falling back to benchmark uncertainty warm-start.",
                        )
                        warm_start_uncertainties = nothing
                        master_initial_pool_source = ""
                    end
                end
            end
        end

        if use_consistent_warm_start && warm_start_uncertainties !== nothing && !isempty(warm_start_uncertainties)
            uncertainties = OrderedDict{Int, Vector{Float64}}(
                i => Float64.(u) for (i, u) in enumerate(warm_start_uncertainties)
            )
            logmsg(
                "Using consistent training-data CSV scenarios as the discrete MP seed pool " *
                "for instance $instance_key | count=$(length(uncertainties))",
            )
            master_initial_pool_source =
                isempty(master_initial_pool_source) ?
                "consistent_training_csv:$(consistent_warm_data_root)" :
                master_initial_pool_source
        else
            uncertainty_path = joinpath(
                resolve_project_path(
                    benchmark_uncertainty_root_override,
                    joinpath(working_dir, "data", "benchmark_uncertainties"),
                ),
                "size_$(instance_size)",
                "scenarios_budget_$(budget_g)_bnp_n2ro.csv",
            )
            isfile(uncertainty_path) || error("Uncertainty file not found: $uncertainty_path")

            uncertainties_df = CSV.File(uncertainty_path) |> DataFrame
            uncertainties = OrderedDict{Int, Vector{Float64}}(
                i => Float64.(vcat(row...)) for (i, row) in enumerate(eachrow(uncertainties_df))
            )
            logmsg(
                "Using benchmark uncertainty CSV scenarios as the discrete MP seed pool for instance $instance_key | " *
                "path=$(uncertainty_path) | count=$(length(uncertainties))",
            )
            master_initial_pool_source = "benchmark_uncertainty_csv:$(abspath(uncertainty_path))"
        end
        validation_source_key = "$(master_initial_pool_source)|size=$(instance_size)|gamma=$(budget_g)"
        if !(validation_source_key in validated_discrete_master_pool_sources)
            validate_discrete_master_pool!(
                uncertainties,
                instance_size,
                budget_g,
                master_initial_pool_source,
            )
            push!(validated_discrete_master_pool_sources, validation_source_key)
        end
        logmsg(
            "Uncertainty separation verified for instance $instance_key: " *
            "MP seed pool=finite CSV scenarios; adversarial oracle=continuous " *
            (second_stage_solver == "lp_ascent" ? "DeepSet LP-ascent polytope." : "NN-MIP polytope."),
        )

        try
            start_time_sec = time()
            current_instance_time_limit_sec =
                instance_time_limit_by_size_sec[instance_size]
            logmsg(
                "ARO instance time limit for $instance_key: " *
                "$(current_instance_time_limit_sec) sec",
            )

            results = solve_ML_accelerated_CCG_lagrangian_budget_mip(
                master_phase1_env,
                master_exact_env,
                adversarial_single_env,
                uncertainties,
                warm_start_num,
                instance_size,
                seed,
                f_g,
                p_bar_g,
                t_g,
                p_hat_g,
                C_g,
                w_g,
                budget_g,
                ml_model_score,
                inst_scaler_score,
                uncert_scaler_score,
                out_scaler_score,
                lambda_val,
                category,
                lambda_multiplier,
                deepset_bundle;
                master_solver = master_solver,
                second_stage_solver = second_stage_solver,
                lp_ascent_ctx = lp_ascent_ctx,
                deepset_time_limit_sec = deepset_mip_time_limit_sec,
                deepset_retry_on_no_solution = deepset_mip_retry_on_no_solution,
                deepset_retry_time_limit_sec = deepset_mip_retry_time_limit_sec,
                deepset_retry_mip_focus = deepset_mip_retry_mip_focus,
                deepset_retry_heuristics = deepset_mip_retry_heuristics,
                deepset_mip_relative_gap = deepset_mip_relative_gap,
                deepset_mip_absolute_gap = deepset_mip_absolute_gap,
                warm_start_uncertainties = warm_start_uncertainties,
                instance_time_limit_sec = current_instance_time_limit_sec,
                max_ccg_iterations = max_ccg_iterations,
                heuristic_gap_tolerance = heuristic_gap_tolerance,
                stagnation_patience = stagnation_patience,
                stagnation_min_elapsed_sec = stagnation_min_elapsed_sec,
                stagnation_abs_improvement = stagnation_abs_improvement,
                stagnation_rel_improvement = stagnation_rel_improvement,
                master_initial_pool_source = master_initial_pool_source,
                lp_ascent_use_master_starts = lp_ascent_use_master_starts,
                lp_ascent_master_start_limit = lp_ascent_master_start_limit,
                lp_ascent_cache_by_decision = lp_ascent_cache_by_decision,
                lp_ascent_seed_stride = lp_ascent_seed_stride,
                lp_portfolio_enabled = lp_portfolio_enabled,
                lp_portfolio_exact_eval_limit = lp_portfolio_exact_eval_limit,
                lp_portfolio_predicted_top_k = lp_portfolio_predicted_top_k,
                lp_portfolio_diverse_k = lp_portfolio_diverse_k,
                lp_portfolio_history_k = lp_portfolio_history_k,
                lp_portfolio_diversity_threshold = lp_portfolio_diversity_threshold,
                lp_portfolio_cuts_per_iteration = lp_portfolio_cuts_per_iteration,
                lp_portfolio_dedup_digits = lp_portfolio_dedup_digits,
                lp_rescue_enabled = lp_rescue_enabled,
                lp_rescue_max_uses = lp_rescue_max_uses,
                lp_rescue_exact_eval_limit = lp_rescue_exact_eval_limit,
                lp_rescue_predicted_top_k = lp_rescue_predicted_top_k,
                lp_rescue_diverse_k = lp_rescue_diverse_k,
                lp_rescue_history_k = lp_rescue_history_k,
                lp_rescue_cuts_per_use = lp_rescue_cuts_per_use,
                lp_rescue_min_remaining_sec = lp_rescue_min_remaining_sec,
                lp_rescue_followup_stagnation_enabled =
                    lp_rescue_followup_stagnation_enabled,
                lp_rescue_followup_max_iterations =
                    lp_rescue_followup_max_iterations,
                lp_terminal_audit_enabled = lp_terminal_audit_enabled,
                lp_terminal_audit_exact_eval_limit =
                    lp_terminal_audit_exact_eval_limit,
                lp_terminal_audit_predicted_top_k =
                    lp_terminal_audit_predicted_top_k,
                lp_terminal_audit_diverse_k = lp_terminal_audit_diverse_k,
                lp_terminal_audit_history_k = lp_terminal_audit_history_k,
                lp_terminal_audit_top_candidate_limit =
                    lp_terminal_audit_top_candidate_limit,
            )

            elapsed_sec = time() - start_time_sec
            final_results[instance_key] = results
            final_times[instance_key] = Dict(
                "elapsed_seconds" => elapsed_sec,
                "finished_at" => string(Dates.now()),
            )

            save_json(json_results_path, final_results)
            save_json(json_times_path, final_times)
            last_result = results["last_iteration_result"]
            logmsg(
                "Instance $instance_key completed with status=$(last_result["status"]) " *
                "reason=$(last_result["termination_reason"]) heuristic_gap=$(last_result["heuristic_gap"])",
            )
            logmsg("Saved results for instance $instance_key (time: $(round(elapsed_sec, digits=2)) seconds)")
            logmsg("-------------------------------------------------------------------")

        catch e
            bt = catch_backtrace()
            logmsg("Error processing instance $instance_key: $(sprint(showerror, e))")
            logmsg("Stacktrace for $instance_key:")
            logmsg(sprint(io -> showerror(io, e, bt)))
            final_results[instance_key] = OrderedDict(
                "status" => "error",
                "error_type" => string(typeof(e)),
                "error_message" => sprint(showerror, e),
            )
            final_times[instance_key] = Dict(
                "elapsed_seconds" => 0.0,
                "finished_at" => string(Dates.now()),
                "status" => "error",
            )
            save_json(json_results_path, final_results)
            save_json(json_times_path, final_times)

            if continue_on_instance_error
                logmsg("Continuing to next instance because continue_on_instance_error=true")
                continue
            else
                logmsg("Stopping current lambda run at this instance.")
                rethrow(e)
            end
        end
    end
end

logmsg("All lambda multipliers processed. Results saved.")
