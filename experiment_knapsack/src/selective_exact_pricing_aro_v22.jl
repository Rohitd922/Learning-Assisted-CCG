"""
Exact global adversarial pricing for a fixed knapsack first-stage decision.

This is the same cutting-plane construction used by Neur2RO's
`two_ro/kp.py::evaluate_first_stage_solution`: a continuous budgeted-uncertainty
master maximizes an epigraph variable, while exact binary recourse solutions
generate globally valid affine upper cuts.  Equality of the master upper bound
and exact recourse value certifies the fixed-x worst case.
"""

function v22_env_int(name::String, default::Int)
    return parse(Int, get(ENV, name, string(default)))
end

function v22_env_float(name::String, default::Float64)
    return parse(Float64, get(ENV, name, string(default)))
end

function v22_exact_recourse_at_uncertainty(
    model_env,
    first_stage_decision,
    uncertainty,
    instance_size,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w,
)
    model = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(model_env)))
    set_optimizer_attribute(model, "OutputFlag", 0)
    @variable(model, y[1:instance_size], Bin)
    @variable(model, r[1:instance_size], Bin)
    @constraint(model, sum(w[j] * y[j] + t[j] * r[j] for j in 1:instance_size) <= C)
    @constraint(model, [j = 1:instance_size], y[j] <= first_stage_decision[j])
    @constraint(model, [j = 1:instance_size], r[j] <= y[j])
    first_stage = sum(
        (f[j] - p_bar[j]) * first_stage_decision[j] for j in 1:instance_size
    )
    @objective(
        model,
        Min,
        first_stage + sum(
            (p_hat[j] * uncertainty[j] - f[j]) * y[j] -
            p_hat[j] * uncertainty[j] * r[j] for j in 1:instance_size
        ),
    )
    optimize!(model)
    termination_status(model) == MOI.OPTIMAL || error(
        "V22 exact pricing recourse failed: $(termination_status(model))",
    )
    return Float64(objective_value(model)), Float64.(value.(y)), Float64.(value.(r))
end

function v22_add_pricing_cut!(
    model,
    z,
    xi,
    first_stage_decision,
    y,
    r,
    instance_size,
    f,
    p_bar,
    p_hat,
)
    first_stage = sum(
        (f[j] - p_bar[j]) * first_stage_decision[j] for j in 1:instance_size
    )
    return @constraint(
        model,
        z <= first_stage + sum(
            (p_hat[j] * xi[j] - f[j]) * y[j] -
            p_hat[j] * xi[j] * r[j] for j in 1:instance_size
        ),
    )
end

function solve_adversarial_global_exact_v22(
    model_env,
    first_stage_decision,
    instance_size,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w,
    gamma;
    warm_start_uncertainty = nothing,
)
    started = time()
    absolute_tolerance = max(0.0, v22_env_float("MIPAP_V22_EXACT_ABS_TOL", 1.0e-3))
    relative_tolerance = max(0.0, v22_env_float("MIPAP_V22_EXACT_REL_TOL", 1.0e-8))
    max_iterations = max(1, v22_env_int("MIPAP_V22_EXACT_MAX_ITER", 10000))
    model = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(model_env)))
    set_optimizer_attribute(model, "OutputFlag", 0)
    @variable(model, 0 <= xi[1:instance_size] <= 1)
    @variable(model, z <= 1.0e10)
    @constraint(model, sum(xi) <= Float64(gamma))
    @objective(model, Max, z)

    initial_uncertainty = warm_start_uncertainty === nothing ?
        zeros(Float64, instance_size) :
        clamp.(Float64.(warm_start_uncertainty), 0.0, 1.0)
    if sum(initial_uncertainty) > Float64(gamma) + 1.0e-9
        initial_uncertainty .*= Float64(gamma) / sum(initial_uncertainty)
    end
    _, initial_y, initial_r = v22_exact_recourse_at_uncertainty(
        model_env,
        first_stage_decision,
        initial_uncertainty,
        instance_size,
        f,
        p_bar,
        t,
        p_hat,
        C,
        w,
    )
    v22_add_pricing_cut!(
        model, z, xi, first_stage_decision, initial_y, initial_r,
        instance_size, f, p_bar, p_hat,
    )

    final_uncertainty = initial_uncertainty
    final_objective = NaN
    final_upper_bound = Inf
    cut_count = 1
    pricing_iterations = 0
    while pricing_iterations < max_iterations
        pricing_iterations += 1
        optimize!(model)
        termination_status(model) == MOI.OPTIMAL || error(
            "V22 exact pricing master failed: $(termination_status(model))",
        )
        candidate_uncertainty = clamp.(Float64.(value.(xi)), 0.0, 1.0)
        candidate_upper_bound = Float64(objective_value(model))
        candidate_objective, y, r = v22_exact_recourse_at_uncertainty(
            model_env,
            first_stage_decision,
            candidate_uncertainty,
            instance_size,
            f,
            p_bar,
            t,
            p_hat,
            C,
            w,
        )
        tolerance = max(
            absolute_tolerance,
            relative_tolerance * max(
                1.0, abs(candidate_upper_bound), abs(candidate_objective),
            ),
        )
        final_uncertainty = candidate_uncertainty
        final_objective = candidate_objective
        final_upper_bound = candidate_upper_bound
        if candidate_objective >= candidate_upper_bound - tolerance
            return OrderedDict{String, Any}(
                "certified" => true,
                "objective_value" => candidate_objective,
                "objective_upper_bound" => candidate_upper_bound,
                "absolute_certification_gap" =>
                    max(candidate_upper_bound - candidate_objective, 0.0),
                "selected_uncertainty" => candidate_uncertainty,
                "pricing_iterations" => pricing_iterations,
                "cut_count" => cut_count,
                "solve_seconds" => time() - started,
                "termination_reason" => "exact_pricing_bound_closed",
                "reference_algorithm" => "neur2ro_kp_cutting_plane",
            )
        end
        v22_add_pricing_cut!(
            model, z, xi, first_stage_decision, y, r,
            instance_size, f, p_bar, p_hat,
        )
        cut_count += 1
    end
    error(
        "V22 exact pricing exceeded max iterations $(max_iterations); " *
        "last_objective=$(final_objective), last_upper_bound=$(final_upper_bound)",
    )
end

function v22_should_run_exact_checkpoint(
    iteration::Int,
    candidate_objective::Float64,
    master_objective::Float64,
    max_ccg_iterations::Int,
)
    interval = max(1, v22_env_int("MIPAP_V22_EXACT_INTERVAL", 3))
    regret_threshold = max(
        0.0, v22_env_float("MIPAP_V22_EXACT_REGRET_THRESHOLD", 1.0e-3),
    )
    denominator = max(abs(candidate_objective), abs(master_objective), 1.0e-10)
    candidate_violation = max(
        (candidate_objective - master_objective) / denominator, 0.0,
    )
    return iteration % interval == 0 ||
        candidate_violation <= regret_threshold ||
        iteration >= max_ccg_iterations
end
