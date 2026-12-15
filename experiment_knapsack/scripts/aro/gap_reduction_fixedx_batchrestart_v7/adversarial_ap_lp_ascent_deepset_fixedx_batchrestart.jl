"""
V7 strict fixed-x LP ascent with semantics-preserving cross-restart batching.

V6 supplies the validated fixed-x evaluator and unchanged solver/result plumbing.
This version replaces only the restart scheduler: independent active restarts share
one uncertainty-gradient call and one line-search scoring call per ascent round.
"""

include(joinpath(@__DIR__, "..", "gap_reduction_fixedx_fast_v6", "adversarial_ap_lp_ascent_deepset_fixedx_fast.jl"))

const BATCH_RESTART_BACKEND_PATH = joinpath(@__DIR__, "batch_restart_backend.py")
const BATCH_RESTART_BACKEND = begin
    isfile(BATCH_RESTART_BACKEND_PATH) || error("Missing batch-restart backend: $(BATCH_RESTART_BACKEND_PATH)")
    spec = PY_IMPORTLIB_UTIL.spec_from_file_location(
        "knapsack_fixed_x_batch_restart_backend_v7",
        BATCH_RESTART_BACKEND_PATH,
    )
    mod = PY_IMPORTLIB_UTIL.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod
end

function uncertainty_matrices_batch(
    XI_base::Matrix{Float32},
    uncertainties::Vector{Vector{Float64}},
    j_unc::Int,
    active_Nxi::Int,
    uncertainty_scale_offset::Float64,
    uncertainty_scale_denom::Float64,
)
    matrices = Matrix{Float32}[]
    sizehint!(matrices, length(uncertainties))
    for uncertainty in uncertainties
        XI_candidate = copy(XI_base)
        write_uncertainty_column!(
            XI_candidate,
            uncertainty,
            j_unc,
            active_Nxi,
            uncertainty_scale_offset,
            uncertainty_scale_denom,
        )
        push!(matrices, XI_candidate)
    end
    return matrices_to_numpy_float32(matrices)
end

function evaluate_output_and_grad_unc_batch(
    evaluator,
    XI_base::Matrix{Float32},
    uncertainties::Vector{Vector{Float64}},
    j_unc::Int,
    active_Nxi::Int,
    uncertainty_scale_offset::Float64,
    uncertainty_scale_denom::Float64,
)
    input_batch = uncertainty_matrices_batch(
        XI_base,
        uncertainties,
        j_unc,
        active_Nxi,
        uncertainty_scale_offset,
        uncertainty_scale_denom,
    )
    result = BATCH_RESTART_BACKEND.outputs_and_uncertainty_gradients(
        evaluator,
        input_batch,
        j_unc - 1,
        active_Nxi,
        uncertainty_scale_denom,
    )
    objectives = pyconvert(Vector{Float64}, result[0])
    gradients = pyconvert(Matrix{Float64}, result[1])
    size(gradients) == (length(uncertainties), active_Nxi) ||
        error("Unexpected batched gradient shape: $(size(gradients))")
    return objectives, gradients
end

function run_lp_ascent(
    evaluator,
    x_batch,
    mx_batch,
    mxi_batch,
    XI_base::Matrix{Float32},
    j_unc::Int,
    active_Nxi::Int,
    gamma::Float64;
    num_restarts::Int,
    max_iter::Int,
    tol_improve::Float64,
    step_tol::Float64,
    step_sizes::Vector{Float64},
    seed::Int,
    initial_points::Vector{Vector{Float64}},
    uncertainty_scale_offset::Float64,
    uncertainty_scale_denom::Float64,
    verbose::Bool,
)
    rng = MersenneTwister(seed)
    n = active_Nxi
    base_unc = project_box_budget(
        [Float64(XI_base[i, j_unc]) * uncertainty_scale_denom + uncertainty_scale_offset for i in 1:n],
        gamma,
    )

    seeded_points = Vector{Vector{Float64}}()
    seeded_keys = Set{UInt64}()
    push!(seeded_points, copy(base_unc))
    push!(seeded_keys, lp_ascent_key(base_unc))
    for pt in initial_points
        length(pt) >= n || continue
        xi0 = project_box_budget(Float64.(pt[1:n]), gamma)
        key = lp_ascent_key(xi0)
        key in seeded_keys && continue
        push!(seeded_points, xi0)
        push!(seeded_keys, key)
    end

    XI_work = copy(XI_base)
    best_unc = copy(base_unc)
    best_obj = evaluate_output_only(
        evaluator, x_batch, mx_batch, mxi_batch, XI_work, base_unc, j_unc, n,
        uncertainty_scale_offset, uncertainty_scale_denom,
    )
    best_restart = 1
    total_iters = 0
    total_restarts = max(max(1, num_restarts), length(seeded_points))
    valid_steps = [alpha for alpha in step_sizes if 0.0 < alpha <= 1.0]

    # Generate starts in the identical restart order before any batched model work.
    xi_current = Vector{Vector{Float64}}(undef, total_restarts)
    for r in 1:total_restarts
        xi_current[r] =
            r <= length(seeded_points) ? copy(seeded_points[r]) : sample_feasible_xi(n, gamma, rng)
    end
    initial_batch = uncertainty_matrices_batch(
        XI_base,
        xi_current,
        j_unc,
        n,
        uncertainty_scale_offset,
        uncertainty_scale_denom,
    )
    current_objectives = py_array_to_vector64(evaluator.outputs_from_numpy(initial_batch))
    length(current_objectives) == total_restarts || error("Initial restart objective count mismatch")
    restart_best_uncertainties = [copy(value) for value in xi_current]
    restart_best_objectives = copy(current_objectives)
    restart_iterations = zeros(Int, total_restarts)
    visited = [Set{UInt64}([lp_ascent_key(xi_current[r])]) for r in 1:total_restarts]
    active = trues(total_restarts)
    histories = [Vector{Dict{String, Any}}() for _ in 1:total_restarts]
    if verbose
        for r in 1:total_restarts
            println("[LPA-FIXED-X-BATCH] restart=$r init_obj=$(round(current_objectives[r], digits=8))")
        end
    end

    for iter in 1:max_iter
        active_indices = findall(active)
        isempty(active_indices) && break
        total_iters += length(active_indices)
        for r in active_indices
            restart_iterations[r] = iter
        end

        active_uncertainties = [xi_current[r] for r in active_indices]
        gradient_objectives, gradient_matrix = evaluate_output_and_grad_unc_batch(
            evaluator,
            XI_base,
            active_uncertainties,
            j_unc,
            n,
            uncertainty_scale_offset,
            uncertainty_scale_denom,
        )

        search_restarts = Int[]
        directions = Dict{Int, Vector{Float64}}()
        for (row, r) in enumerate(active_indices)
            current_objectives[r] = gradient_objectives[row]
            gradient = Vector{Float64}(gradient_matrix[row, :])
            xi_lp = solve_budget_lp_oracle(gradient, gamma)
            max_step = maximum(abs.(xi_lp .- xi_current[r]))
            if max_step <= step_tol
                active[r] = false
                verbose && println("[LPA-FIXED-X-BATCH] restart=$r iter=$iter stationary (step=$max_step)")
            else
                push!(search_restarts, r)
                directions[r] = xi_lp
            end
        end
        isempty(search_restarts) && continue

        line_candidates = Vector{Vector{Float64}}()
        sizehint!(line_candidates, length(search_restarts) * length(valid_steps))
        for r in search_restarts
            xi_lp = directions[r]
            append!(
                line_candidates,
                [@. xi_current[r] + alpha * (xi_lp - xi_current[r]) for alpha in valid_steps],
            )
        end
        line_objectives = evaluate_line_search_batch(
            evaluator,
            XI_base,
            line_candidates,
            j_unc,
            n,
            uncertainty_scale_offset,
            uncertainty_scale_denom,
        )
        length(line_objectives) == length(line_candidates) || error("Line-search objective count mismatch")

        offset = 0
        for r in search_restarts
            xi_next = xi_current[r]
            obj_next = current_objectives[r]
            improved = false
            for local_index in eachindex(valid_steps)
                candidate = line_candidates[offset + local_index]
                obj_try = line_objectives[offset + local_index]
                if obj_try > obj_next + tol_improve
                    obj_next = obj_try
                    xi_next = candidate
                    improved = true
                end
            end
            offset += length(valid_steps)
            push!(histories[r], Dict{String, Any}(
                "restart" => r,
                "iter" => iter,
                "obj" => obj_next,
                "obj_prev" => current_objectives[r],
                "sum_xi" => sum(xi_next),
            ))
            if !improved
                active[r] = false
                verbose && println("[LPA-FIXED-X-BATCH] restart=$r iter=$iter no improvement")
                continue
            end

            xi_current[r] = xi_next
            current_objectives[r] = obj_next
            if obj_next > restart_best_objectives[r] + tol_improve
                restart_best_objectives[r] = obj_next
                restart_best_uncertainties[r] = copy(xi_next)
            end
            if obj_next > best_obj + tol_improve
                best_obj = obj_next
                best_unc = copy(xi_next)
                best_restart = r
            end
            key = lp_ascent_key(xi_next)
            if key in visited[r]
                active[r] = false
                verbose && println("[LPA-FIXED-X-BATCH] restart=$r iter=$iter cycle detected")
            else
                push!(visited[r], key)
            end
        end
    end

    history = Vector{Dict{String, Any}}()
    restart_solutions = Vector{Dict{String, Any}}()
    for r in 1:total_restarts
        append!(history, histories[r])
        push!(restart_solutions, Dict{String, Any}(
            "restart" => r,
            "objective" => restart_best_objectives[r],
            "xi_uncertainty" => restart_best_uncertainties[r],
            "iters" => restart_iterations[r],
        ))
    end
    sort!(restart_solutions; by = rec -> Float64(rec["objective"]), rev = true)
    if !isempty(restart_solutions)
        best_endpoint = select_best_lp_ascent_restart(restart_solutions)
        best_obj = best_endpoint.objective
        best_unc = best_endpoint.uncertainty
        best_restart = best_endpoint.restart
    end
    return (
        best_unc = best_unc,
        best_obj = best_obj,
        best_restart = best_restart,
        total_iters = total_iters,
        history = history,
        restart_solutions = restart_solutions,
        cross_restart_batched = true,
    )
end
