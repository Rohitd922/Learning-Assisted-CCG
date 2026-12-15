"""
V22 persistent, warm-started learned-active exact master for robust knapsack.

The neural network is used only to rank accumulated scenarios and must satisfy
the strict fixed-x contract implemented by `learned_active_exact_master_aro_v2.jl`.
Every omitted accumulated scenario is evaluated exactly before returning, so
the restricted master is certified over its complete finite pool.  Unlike V21,
the JuMP/Gurobi model and incumbent are retained as scenarios are appended.
"""

mutable struct V22PersistentMasterState
    instance_size::Int
    f::Vector{Float64}
    p_bar::Vector{Float64}
    t::Vector{Float64}
    p_hat::Vector{Float64}
    C::Float64
    w::Vector{Float64}
    model::Any
    X::Any
    mu::Any
    y::Dict{Int, Any}
    r::Dict{Int, Any}
    robust_constraints::Dict{Int, Any}
    scenarios::Dict{Int, Vector{Float64}}
    active_indices::Set{Int}
    last_values::Dict{Any, Float64}
    last_x::Union{Nothing, Vector{Float64}}
    cumulative_master_calls::Int
end

const V22_PERSISTENT_MASTER_STATE = Ref{Any}(nothing)

function v22_same_instance(state, instance_size, f, p_bar, t, p_hat, C, w)
    state isa V22PersistentMasterState || return false
    return state.instance_size == instance_size &&
        state.C == Float64(C) &&
        state.f == Float64.(f) &&
        state.p_bar == Float64.(p_bar) &&
        state.t == Float64.(t) &&
        state.p_hat == Float64.(p_hat) &&
        state.w == Float64.(w)
end

function v22_new_persistent_master_state(
    master_exact_env, instance_size, f, p_bar, t, p_hat, C, w,
)
    model = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(master_exact_env)))
    set_optimizer_attribute(model, "OutputFlag", 0)
    X = @variable(model, [1:instance_size], Bin, lower_bound = 0, upper_bound = 1,
        base_name = "v22_X")
    mu = @variable(model, base_name = "v22_mu")
    @objective(model, Min, mu)
    return V22PersistentMasterState(
        instance_size,
        Float64.(f),
        Float64.(p_bar),
        Float64.(t),
        Float64.(p_hat),
        Float64(C),
        Float64.(w),
        model,
        X,
        mu,
        Dict{Int, Any}(),
        Dict{Int, Any}(),
        Dict{Int, Any}(),
        Dict{Int, Vector{Float64}}(),
        Set{Int}(),
        Dict{Any, Float64}(),
        nothing,
        0,
    )
end

function v22_add_master_scenario!(state::V22PersistentMasterState, index::Int, uncertainty)
    index in state.active_indices && return false
    n = state.instance_size
    u = Float64.(uncertainty)
    length(u) == n || error("V22 master scenario dimension mismatch")
    y = @variable(
        state.model,
        [1:n],
        Bin,
        lower_bound = 0,
        upper_bound = 1,
        base_name = "v22_y_$(index)",
    )
    r = @variable(
        state.model,
        [1:n],
        Bin,
        lower_bound = 0,
        upper_bound = 1,
        base_name = "v22_r_$(index)",
    )
    first_stage = sum((state.f[j] - state.p_bar[j]) * state.X[j] for j in 1:n)
    recourse = sum(
        (state.p_hat[j] * u[j] - state.f[j]) * y[j] -
        state.p_hat[j] * u[j] * r[j] for j in 1:n
    )
    robust_constraint = @constraint(state.model, first_stage + recourse <= state.mu)
    @constraint(
        state.model,
        sum(state.w[j] * y[j] + state.t[j] * r[j] for j in 1:n) <= state.C,
    )
    @constraint(state.model, [j = 1:n], y[j] <= state.X[j])
    @constraint(state.model, [j = 1:n], r[j] <= y[j])
    state.y[index] = y
    state.r[index] = r
    state.robust_constraints[index] = robust_constraint
    state.scenarios[index] = u
    push!(state.active_indices, index)
    return true
end

function v22_apply_master_warm_start!(state::V22PersistentMasterState)
    for (variable, start) in state.last_values
        try
            set_start_value(variable, start)
        catch
            # A stale variable reference can only arise after a solver-side
            # rebuild; skipping it is safe because all starts are optional.
        end
    end
    for index in state.active_indices
        if !haskey(state.last_values, state.y[index][1])
            for j in 1:state.instance_size
                set_start_value(state.y[index][j], 0.0)
                set_start_value(state.r[index][j], 0.0)
            end
        end
    end
end

function v22_optimize_persistent_master!(state::V22PersistentMasterState)
    isempty(state.active_indices) && error("V22 persistent master has no active scenario")
    v22_apply_master_warm_start!(state)
    started = time()
    optimize!(state.model)
    elapsed = time() - started
    diagnostics = require_usable_mip_solution(state.model, "v22_persistent_exact_master")
    comparison_adequate = comparison_quality_adequate(diagnostics, 0.0)
    comparison_adequate || error(
        "V22 persistent exact master did not reach exact comparison quality: " *
        "status=$(diagnostics.termination_status), gap=$(diagnostics.solver_relative_gap)",
    )
    state.last_values = Dict{Any, Float64}(
        variable => value(variable) for variable in all_variables(state.model)
    )
    state.last_x = abs.(Float64.(value.(state.X)))
    state.cumulative_master_calls += 1
    return diagnostics, elapsed
end

function v22_build_master_result(
    state::V22PersistentMasterState,
    diagnostics,
    finite_worst_case,
    pool_size::Int,
)
    ordered_active = sort!(collect(state.active_indices))
    slacks = Float64[
        normalized_rhs(state.robust_constraints[index]) -
        JuMP.value(state.robust_constraints[index]) for index in ordered_active
    ]
    selected_active = ordered_active[argmin(slacks)]
    result = OrderedDict{Any, Any}()
    result["iteration"] = 1
    result["master_solver"] = "persistent_learned_active_exact_restricted_master"
    result["master_decision_phase1"] = copy(state.last_x)
    result["selected_uncertainty_phase1"] = copy(state.scenarios[selected_active])
    result["selected_uncertainty_phase2"] =
        Float64.(finite_worst_case["selected_uncertainty"])
    result["objective_value_phase1_exact_master"] = objective_value(state.model)
    result["objective_value_master_second_stage"] =
        finite_worst_case["max_objective_value"]
    result["all_phase2_objective_values"] = finite_worst_case["all_objective_values"]
    result["objective_value"] = objective_value(state.model)
    result["uncertainty_constraint_slack"] = slacks
    result["exact_objective_termination_status"] = diagnostics.termination_status
    result["exact_objective_primal_status"] = diagnostics.primal_status
    result["exact_objective_terminated_for_incumbent_stall"] =
        diagnostics.terminated_for_incumbent_stall
    result["exact_objective_incumbent_stall_recovery_attempted"] =
        diagnostics.incumbent_stall_recovery_attempted
    result["exact_objective_incumbent_stall_recovery_completed"] =
        diagnostics.incumbent_stall_recovery_completed
    result["exact_objective_incumbent_stall_recovery_skipped_deadline_exhausted"] =
        diagnostics.incumbent_stall_recovery_skipped_deadline_exhausted
    result["exact_objective_solver_relative_gap"] = diagnostics.solver_relative_gap
    result["exact_objective_solver_objective_bound"] = diagnostics.solver_objective_bound
    result["exact_objective_comparison_gap_limit"] = 0.0
    result["exact_objective_comparison_quality_adequate"] = true
    result["num_master_uncertainties"] = pool_size
    return result
end

function solve_master_persistent_learned_active_restricted_ccg_v22(
    master_exact_env,
    master_verification_env,
    instance_size::Int,
    master_uncertainty_dict,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w,
    gamma,
    deepset_bundle::Dict{String, Any},
    lp_ascent_ctx::Dict{String, Any},
)
    isempty(master_uncertainty_dict) && error("V22 master scenario pool is empty")
    pool_size = length(master_uncertainty_dict)
    state = V22_PERSISTENT_MASTER_STATE[]
    if !v22_same_instance(state, instance_size, f, p_bar, t, p_hat, C, w)
        state = v22_new_persistent_master_state(
            master_exact_env, instance_size, f, p_bar, t, p_hat, C, w,
        )
        V22_PERSISTENT_MASTER_STATE[] = state
    end

    top_k = max(0, active_master_env_int("MIPAP_ACTIVE_MASTER_TOP_K", 2))
    recent = max(1, active_master_env_int("MIPAP_ACTIVE_MASTER_RECENT", 2))
    correction_batch = max(
        1, active_master_env_int("MIPAP_ACTIVE_MASTER_CORRECTION_BATCH", 3),
    )
    relative_tolerance = max(
        0.0, active_master_env_float("MIPAP_ACTIVE_MASTER_REL_TOL", 1.0e-8),
    )
    absolute_tolerance = max(
        0.0, active_master_env_float("MIPAP_ACTIVE_MASTER_ABS_TOL", 1.0e-8),
    )

    invocation_master_calls = 0
    invocation_master_seconds = 0.0
    audit_seconds = 0.0
    correction_rounds = 0
    audited_omitted_count = 0
    solve_records = Dict{String, Any}[]
    added_this_call = 0

    mandatory_indices = Set{Int}([1])
    for index in max(1, pool_size - recent + 1):pool_size
        push!(mandatory_indices, index)
    end
    for index in mandatory_indices
        added_this_call += v22_add_master_scenario!(
            state, index, master_uncertainty_dict[index],
        ) ? 1 : 0
    end

    diagnostics = nothing
    if state.last_x === nothing
        diagnostics, elapsed = v22_optimize_persistent_master!(state)
        invocation_master_calls += 1
        invocation_master_seconds += elapsed
    end
    ranking_x = copy(state.last_x)
    neural_scores, fixed_x_contract = score_master_pool_strict_fixed_x(
        lp_ascent_ctx,
        deepset_bundle,
        ranking_x,
        master_uncertainty_dict,
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
        gamma,
    )
    ranked_indices = sortperm(
        collect(1:pool_size); by = index -> (-Float64(neural_scores[index]), index),
    )
    for index in Iterators.take(ranked_indices, min(top_k, pool_size))
        added_this_call += v22_add_master_scenario!(
            state, index, master_uncertainty_dict[index],
        ) ? 1 : 0
    end

    # One exact solve per outer iteration after the first ranking pass.  This
    # replaces V21's preliminary+ranked rebuilds with a persistent warm solve.
    diagnostics, elapsed = v22_optimize_persistent_master!(state)
    invocation_master_calls += 1
    invocation_master_seconds += elapsed
    initial_active_size = length(state.active_indices)

    while true
        master_objective = Float64(objective_value(state.model))
        omitted_indices = [
            index for index in 1:pool_size if !(index in state.active_indices)
        ]
        if isempty(omitted_indices)
            push!(solve_records, Dict{String, Any}(
                "active_size" => length(state.active_indices),
                "omitted_count" => 0,
                "master_objective" => master_objective,
                "violations" => 0,
            ))
            break
        end
        omitted_dict = active_master_subset_dict(master_uncertainty_dict, omitted_indices)
        audit_started = time()
        audit = solve_adversarial_enumeration_exact(
            master_verification_env,
            state.last_x,
            omitted_dict,
            instance_size,
            f,
            p_bar,
            t,
            p_hat,
            C,
            w,
        )
        audit_seconds += time() - audit_started
        objective_values = Float64.(audit["all_objective_values"])
        audited_omitted_count += length(objective_values)
        tolerance = max(
            absolute_tolerance,
            relative_tolerance * max(1.0, abs(master_objective)),
        )
        violating_local = [
            local_index for local_index in eachindex(objective_values)
            if objective_values[local_index] > master_objective + tolerance
        ]
        sort!(violating_local; by = local_index -> -objective_values[local_index])
        push!(solve_records, Dict{String, Any}(
            "active_size" => length(state.active_indices),
            "omitted_count" => length(omitted_indices),
            "master_objective" => master_objective,
            "worst_omitted_objective" => maximum(objective_values),
            "violations" => length(violating_local),
            "audit_tolerance" => tolerance,
        ))
        isempty(violating_local) && break
        for local_index in Iterators.take(
            violating_local, min(correction_batch, length(violating_local)),
        )
            pool_index = omitted_indices[local_index]
            added_this_call += v22_add_master_scenario!(
                state, pool_index, master_uncertainty_dict[pool_index],
            ) ? 1 : 0
        end
        correction_rounds += 1
        correction_rounds <= pool_size ||
            error("V22 active-master correction exceeded finite-pool bound")
        diagnostics, elapsed = v22_optimize_persistent_master!(state)
        invocation_master_calls += 1
        invocation_master_seconds += elapsed
    end

    finite_audit_started = time()
    finite_worst_case = solve_adversarial_enumeration_exact(
        master_verification_env,
        state.last_x,
        master_uncertainty_dict,
        instance_size,
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
    )
    audit_seconds += time() - finite_audit_started
    final_solution = v22_build_master_result(
        state, diagnostics, finite_worst_case, pool_size,
    )
    final_solution["learned_active_master"] = Dict{String, Any}(
        "finite_pool_certified" => true,
        "persistent_model" => true,
        "warm_start_reused" => state.cumulative_master_calls > invocation_master_calls,
        "pool_size" => pool_size,
        "initial_mandatory_size" => length(mandatory_indices),
        "initial_active_size" => initial_active_size,
        "final_active_size" => length(state.active_indices),
        "new_scenarios_added_to_persistent_model" => added_this_call,
        "correction_rounds" => correction_rounds,
        "audited_omitted_count" => audited_omitted_count,
        "master_calls" => invocation_master_calls,
        "cumulative_master_calls" => state.cumulative_master_calls,
        "master_seconds" => invocation_master_seconds,
        "audit_seconds" => audit_seconds,
        "neural_role" => "scenario_ranking_only",
        "ranking_x_source" =>
            state.cumulative_master_calls > invocation_master_calls ?
            "previous_persistent_incumbent" : "initial_mandatory_exact_solve",
        "strict_fixed_x_contract" => fixed_x_contract,
        "solve_records" => solve_records,
    )
    return [final_solution]
end
