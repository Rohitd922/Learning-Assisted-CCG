#!/usr/bin/env julia

using JSON
using Random

if !isdefined(Main, :select_best_lp_ascent_restart)
    include(joinpath(@__DIR__, "lp_ascent_restart_selection.jl"))
end

const PROJECT_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
if !isdefined(Main, :load_training_artifacts)
    include(joinpath(PROJECT_ROOT, "scripts", "second_stage_deepset", "embed_pytorch_to_jump.jl"))
end

"""
In-file configuration for DeepSet LP-ascent adversarial solve.
Set required keys before running this file directly.
"""
const LP_ASCENT_ADV_CONFIG = Dict{String, String}(
    # Required for actual runs
    "x_sample_json" => "",
    "Gamma" => "",
    "instance_size" => "",

    # Optional paths
    "artifact_dir" => "",
    "default_size" => "30",
    "weights_file" => "",
    "out_json" => joinpath(@__DIR__, "lp_ascent_adv_out.json"),
    "out_full_XI" => "false",
    "training_script" => "",

    # Optional model settings (same semantics as embed_pytorch_to_jump.jl)
    "Nx" => "",
    "Nxi" => "",
    "active_Nx" => "",
    "active_Nxi" => "",
    "x_lb" => "0.0",
    "x_ub" => "1.0",
    "xi_lb" => "0.0",
    "xi_ub" => "1.0",
    "enforce_binary_x_feature" => "true",
    "link_inputs_to_masks" => "true",

    # LP-ascent settings
    "num_restarts" => "200",
    "max_iter" => "600",
    "tol_improve" => "1e-8",
    "step_tol" => "1e-12",
    "seed" => "20260312",
    "step_sizes" => "1.0,0.95,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1,0.05,0.02,0.01,0.005",
    "verbose" => "false",
)

function lp_args_from_config(config::Dict{String, String})
    args = Dict{String, String}()
    for (k, v) in config
        if !isempty(v)
            args[k] = v
        end
    end
    return args
end

function parse_matrix(data::Dict{String, Any}, key::String, nrows::Int, ncols::Int)
    haskey(data, key) || error("x_sample_json missing key '$key'")
    raw = data[key]
    raw isa AbstractVector || error("x_sample_json['$key'] must be an array of arrays")
    length(raw) == nrows || error("x_sample_json['$key'] expected $nrows rows, got $(length(raw))")

    M = Matrix{Float64}(undef, nrows, ncols)
    for i in 1:nrows
        row = raw[i]
        row isa AbstractVector || error("x_sample_json['$key'][$i] must be an array")
        length(row) == ncols ||
            error("x_sample_json['$key'][$i] expected $ncols columns, got $(length(row))")
        for j in 1:ncols
            M[i, j] = Float64(row[j])
        end
    end
    return M
end

function parse_vector(data::Dict{String, Any}, key::String, n::Int)
    haskey(data, key) || error("x_sample_json missing key '$key'")
    raw = data[key]
    raw isa AbstractVector || error("x_sample_json['$key'] must be an array")
    length(raw) == n || error("x_sample_json['$key'] expected length $n, got $(length(raw))")
    return [Float64(v) for v in raw]
end

function parse_instance_size(args::Dict{String, String})
    sz_str = get(args, "instance_size", "")
    isempty(sz_str) && error("LP_ASCENT_ADV_CONFIG['instance_size'] is required (e.g., \"30\")")
    sz = parse_int(sz_str, "instance_size")
    sz > 0 || error("instance_size must be > 0")
    return sz
end

function validate_loaded_size!(instance_size::Int, artifact_dir::String, artifacts)
    folder_size = parse_size_from_dirname(basename(normpath(artifact_dir)))
    if folder_size !== nothing && folder_size != instance_size
        error(
            "Artifact folder size mismatch: requested instance_size=$(instance_size) " *
            "but artifact folder is $(basename(artifact_dir)).",
        )
    end
    if artifacts.max_items != instance_size
        error(
            "Loaded model size mismatch: requested instance_size=$(instance_size), " *
            "but model max_items=$(artifacts.max_items).",
        )
    end
end

function parse_float_csv(s::AbstractString, name::AbstractString)
    t = strip(s)
    isempty(t) && return Float64[]
    vals = Float64[]
    for part in split(t, ",")
        p = strip(part)
        isempty(p) && continue
        push!(vals, parse_float(p, name))
    end
    return vals
end

function parse_lp_ascent_settings(args::Dict{String, String})
    num_restarts = parse_int(get(args, "num_restarts", "200"), "num_restarts")
    max_iter = parse_int(get(args, "max_iter", "600"), "max_iter")
    tol_improve = parse_float(get(args, "tol_improve", "1e-8"), "tol_improve")
    step_tol = parse_float(get(args, "step_tol", "1e-12"), "step_tol")
    seed = parse_int(get(args, "seed", "20260312"), "seed")
    step_sizes = parse_float_csv(
        get(args, "step_sizes", "1.0,0.95,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1,0.05,0.02,0.01,0.005"),
        "step_sizes",
    )
    isempty(step_sizes) && error("step_sizes must contain at least one alpha in (0,1]")

    return (
        num_restarts = num_restarts,
        max_iter = max_iter,
        tol_improve = tol_improve,
        step_tol = step_tol,
        seed = seed,
        step_sizes = step_sizes,
    )
end

function resolve_training_script_path(args::Dict{String, String})
    return normpath(
        get(
            args,
            "training_script",
            joinpath(PROJECT_ROOT, "scripts", "second_stage_deepset", "py_training_deepset_all_sizes.py"),
        ),
    )
end

function matrix_to_numpy_float32(M::AbstractMatrix{<:Real})
    nrows, ncols = size(M)
    flat = Vector{Float32}(undef, nrows * ncols)
    k = 1
    @inbounds for i in 1:nrows, j in 1:ncols
        flat[k] = Float32(M[i, j])
        k += 1
    end
    return PY_NUMPY.array(flat, dtype = PY_NUMPY.float32).reshape(nrows, ncols)
end

function vector_to_numpy_float32(v::AbstractVector{<:Real})
    arr = Vector{Float32}(undef, length(v))
    @inbounds for i in eachindex(v)
        arr[i] = Float32(v[i])
    end
    return PY_NUMPY.array(arr, dtype = PY_NUMPY.float32)
end

function build_deepset_torch_model(artifacts, training_script_path::String)
    require_file(training_script_path, "py_training_deepset_all_sizes.py")

    spec = PY_IMPORTLIB_UTIL.spec_from_file_location("deepset_lp_ascent_module", training_script_path)
    mod = PY_IMPORTLIB_UTIL.module_from_spec(spec)
    spec.loader.exec_module(mod)

    nnp = artifacts.cfg["nn_params"]
    model = mod.Neur2RODeepSet(
        x_in_dim = Int(nnp["x_in_dim"]),
        xi_in_dim = Int(nnp["xi_in_dim"]),
        phi_x_dims = to_int_vec(nnp["phi_x_dims"]),
        rho_x_dims = to_int_vec(nnp["rho_x_dims"]),
        phi_xi_dims = to_int_vec(nnp["phi_xi_dims"]),
        rho_xi_dims = to_int_vec(nnp["rho_xi_dims"]),
        value_dims = to_int_vec(nnp["value_dims"]),
        aggregation = string(get(artifacts.cfg, "aggregation", "sum")),
    )

    state_dict = PY_TORCH.load(artifacts.weights_path, map_location = "cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model
end

function build_deepset_lp_ascent_context(args::Dict{String, String})
    instance_size = parse_instance_size(args)
    args = copy(args)
    args["default_size"] = string(instance_size)

    artifact_dir = resolve_artifact_dir(get(args, "artifact_dir", ""), args)
    weights_file = get(args, "weights_file", "")
    weights_file = isempty(weights_file) ? nothing : weights_file
    artifacts = load_training_artifacts(artifact_dir; weights_file = weights_file, verbose = false)
    validate_loaded_size!(instance_size, artifact_dir, artifacts)
    settings = parse_model_settings(args, artifacts)

    j_unc = findfirst(==("uncertainty"), artifacts.xi_feature_order)
    j_unc === nothing && error("'uncertainty' not found in xi_feature_order")

    training_script_path = resolve_training_script_path(args)
    model = build_deepset_torch_model(artifacts, training_script_path)
    lp_settings = parse_lp_ascent_settings(args)

    return (
        instance_size = instance_size,
        artifact_dir = artifact_dir,
        artifacts = artifacts,
        settings = settings,
        j_unc = j_unc,
        model = model,
        lp_settings = lp_settings,
    )
end

function tensor_item_float64(x)
    return pyconvert(Float64, x.detach().cpu().item())
end

function project_box_budget!(x::Vector{Float64}, gamma::Float64)
    @inbounds for i in eachindex(x)
        x[i] = clamp(x[i], 0.0, 1.0)
    end
    s = sum(x)
    if s > gamma + 1e-12
        scale = gamma / s
        @inbounds for i in eachindex(x)
            x[i] *= scale
        end
    end
    return x
end

function project_box_budget(x::Vector{Float64}, gamma::Float64)
    y = copy(x)
    return project_box_budget!(y, gamma)
end

function sample_feasible_xi(n::Int, gamma::Float64, rng::AbstractRNG)
    xi = rand(rng, n)
    return project_box_budget!(xi, gamma)
end

"""
Solve the LP oracle:
max c'x
  s.t. 0 <= x <= 1, sum(x) <= gamma
"""
function solve_budget_lp_oracle(c::Vector{Float64}, gamma::Float64)
    n = length(c)
    x = zeros(Float64, n)
    remaining = min(max(gamma, 0.0), n)
    remaining <= 1e-12 && return x

    order = sortperm(c, rev = true)
    @inbounds for idx in order
        c[idx] <= 0.0 && break
        remaining <= 1e-12 && break
        take = min(1.0, remaining)
        x[idx] = take
        remaining -= take
    end
    return x
end

function write_uncertainty_column!(
    XI_work::Matrix{Float32},
    xi_unc::Vector{Float64},
    j_unc::Int,
    active_Nxi::Int,
    uncertainty_scale_offset::Float64,
    uncertainty_scale_denom::Float64,
)
    uncertainty_scale_denom > 0 || error("uncertainty_scale_denom must be positive.")
    @inbounds for i in 1:active_Nxi
        XI_work[i, j_unc] = Float32((xi_unc[i] - uncertainty_scale_offset) / uncertainty_scale_denom)
    end
    return XI_work
end

function evaluate_output_only(
    model,
    x_batch,
    mx_batch,
    mxi_batch,
    XI_work::Matrix{Float32},
    xi_unc::Vector{Float64},
    j_unc::Int,
    active_Nxi::Int,
    uncertainty_scale_offset::Float64 = 0.0,
    uncertainty_scale_denom::Float64 = 1.0,
)
    write_uncertainty_column!(
        XI_work,
        xi_unc,
        j_unc,
        active_Nxi,
        uncertainty_scale_offset,
        uncertainty_scale_denom,
    )
    xi_np = matrix_to_numpy_float32(XI_work)
    xi_t = PY_TORCH.from_numpy(xi_np).unsqueeze(0)
    y = model(x_batch, xi_t, mx_batch, mxi_batch)
    return tensor_item_float64(y.squeeze())
end

function evaluate_output_and_grad_unc(
    model,
    x_batch,
    mx_batch,
    mxi_batch,
    XI_work::Matrix{Float32},
    xi_unc::Vector{Float64},
    j_unc::Int,
    active_Nxi::Int,
    uncertainty_scale_offset::Float64 = 0.0,
    uncertainty_scale_denom::Float64 = 1.0,
)
    write_uncertainty_column!(
        XI_work,
        xi_unc,
        j_unc,
        active_Nxi,
        uncertainty_scale_offset,
        uncertainty_scale_denom,
    )

    xi_np = matrix_to_numpy_float32(XI_work)
    xi_leaf = PY_TORCH.tensor(xi_np, dtype = PY_TORCH.float32, requires_grad = true)
    xi_batch = xi_leaf.unsqueeze(0)

    model.zero_grad()
    y = model(x_batch, xi_batch, mx_batch, mxi_batch)
    y_scalar = y.squeeze()
    y_scalar.backward()

    grad_full = py_array_to_matrix64(xi_leaf.grad.detach().cpu().numpy())
    grad_unc = Vector{Float64}(undef, active_Nxi)
    @inbounds for i in 1:active_Nxi
        grad_unc[i] = grad_full[i, j_unc] / uncertainty_scale_denom
    end
    return tensor_item_float64(y_scalar), grad_unc
end

function lp_ascent_key(x::Vector{Float64})
    h = UInt64(0)
    @inbounds for v in x
        h = hash(round(v, digits = 8), h)
    end
    return h
end

function run_lp_ascent(
    model,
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

    best_unc = copy(base_unc)
    XI_work = copy(XI_base)
    best_obj = evaluate_output_only(
        model,
        x_batch,
        mx_batch,
        mxi_batch,
        XI_work,
        base_unc,
        j_unc,
        n,
        uncertainty_scale_offset,
        uncertainty_scale_denom,
    )
    best_restart = 1
    total_iters = 0

    history = Vector{Dict{String, Any}}()
    restart_solutions = Vector{Dict{String, Any}}()

    total_restarts = max(max(1, num_restarts), length(seeded_points))
    for r in 1:total_restarts
        xi_cur = r <= length(seeded_points) ? copy(seeded_points[r]) : sample_feasible_xi(n, gamma, rng)
        visited = Set{UInt64}()
        push!(visited, lp_ascent_key(xi_cur))

        obj_cur = evaluate_output_only(
            model,
            x_batch,
            mx_batch,
            mxi_batch,
            XI_work,
            xi_cur,
            j_unc,
            n,
            uncertainty_scale_offset,
            uncertainty_scale_denom,
        )

        verbose && println("[LPA] restart=$r init_obj=$(round(obj_cur, digits=8))")
        restart_best_unc = copy(xi_cur)
        restart_best_obj = obj_cur
        restart_iters = 0

        for iter in 1:max_iter
            restart_iters = iter
            total_iters += 1
            obj_cur, grad = evaluate_output_and_grad_unc(
                model,
                x_batch,
                mx_batch,
                mxi_batch,
                XI_work,
                xi_cur,
                j_unc,
                n,
                uncertainty_scale_offset,
                uncertainty_scale_denom,
            )

            xi_lp = solve_budget_lp_oracle(grad, gamma)
            max_step = maximum(abs.(xi_lp .- xi_cur))

            if max_step <= step_tol
                verbose && println("[LPA] restart=$r iter=$iter stationary (step=$max_step)")
                break
            end

            xi_next = xi_cur
            obj_next = obj_cur
            improved = false

            for alpha in step_sizes
                (0.0 < alpha <= 1.0) || continue
                xi_try = @. xi_cur + alpha * (xi_lp - xi_cur)
                obj_try = evaluate_output_only(
                    model,
                    x_batch,
                    mx_batch,
                    mxi_batch,
                    XI_work,
                    xi_try,
                    j_unc,
                    n,
                    uncertainty_scale_offset,
                    uncertainty_scale_denom,
                )
                if obj_try > obj_next + tol_improve
                    obj_next = obj_try
                    xi_next = xi_try
                    improved = true
                end
            end

            push!(
                history,
                Dict{String, Any}(
                    "restart" => r,
                    "iter" => iter,
                    "obj" => obj_next,
                    "obj_prev" => obj_cur,
                    "sum_xi" => sum(xi_next),
                ),
            )

            if !improved
                verbose && println("[LPA] restart=$r iter=$iter no improvement")
                break
            end

            xi_cur = xi_next
            obj_cur = obj_next

            if obj_cur > restart_best_obj + tol_improve
                restart_best_obj = obj_cur
                restart_best_unc = copy(xi_cur)
            end

            if obj_cur > best_obj + tol_improve
                best_obj = obj_cur
                best_unc = copy(xi_cur)
                best_restart = r
            end

            key = lp_ascent_key(xi_cur)
            if key in visited
                verbose && println("[LPA] restart=$r iter=$iter cycle detected")
                break
            end
            push!(visited, key)

            verbose &&
                (iter <= 3 || iter % 10 == 0) &&
                println("[LPA] restart=$r iter=$iter obj=$(round(obj_cur, digits=8))")
        end

        push!(
            restart_solutions,
            Dict{String, Any}(
                "restart" => r,
                "objective" => restart_best_obj,
                "xi_uncertainty" => restart_best_unc,
                "iters" => restart_iters,
            ),
        )
    end

    sort!(restart_solutions; by = rec -> Float64(rec["objective"]), rev = true)

    # A seeded restart can already be locally stationary. Promote the best
    # restart endpoint even when no ascent step improved its initial point.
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
    )
end

function prepare_deepset_batches(
    X_sample::Matrix{Float64},
    mx_sample::Vector{Float64},
    Nxi::Int,
    active_Nxi::Int,
)
    X32 = Matrix{Float32}(X_sample)
    mx32 = Float32.(mx_sample)
    mxi32 = zeros(Float32, Nxi)
    @inbounds for i in 1:active_Nxi
        mxi32[i] = 1.0f0
    end

    x_batch = PY_TORCH.from_numpy(matrix_to_numpy_float32(X32)).unsqueeze(0)
    mx_batch = PY_TORCH.from_numpy(vector_to_numpy_float32(mx32)).unsqueeze(0)
    mxi_batch = PY_TORCH.from_numpy(vector_to_numpy_float32(mxi32)).unsqueeze(0)
    return x_batch, mx_batch, mxi_batch
end

"""
Run LP-ascent AP solve directly from in-memory arrays.
"""
function solve_deepset_lp_ascent_from_arrays(
    model,
    X_sample::Matrix{Float64},
    mx_sample::Vector{Float64},
    XI_base::Matrix{Float64},
    j_unc::Int,
    active_Nxi::Int,
    Gamma::Float64;
    num_restarts::Int = 200,
    max_iter::Int = 600,
    tol_improve::Float64 = 1e-8,
    step_tol::Float64 = 1e-12,
    step_sizes::Vector{Float64} = [1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005],
    seed::Int = 20260312,
    initial_points::Vector{Vector{Float64}} = Vector{Vector{Float64}}(),
    uncertainty_scale_offset::Float64 = 0.0,
    uncertainty_scale_denom::Float64 = 1.0,
    verbose::Bool = false,
)
    Nxi = size(XI_base, 1)
    x_batch, mx_batch, mxi_batch = prepare_deepset_batches(X_sample, mx_sample, Nxi, active_Nxi)

    t_start = time()
    ascent_result = run_lp_ascent(
        model,
        x_batch,
        mx_batch,
        mxi_batch,
        Matrix{Float32}(XI_base),
        j_unc,
        active_Nxi,
        Gamma;
        num_restarts = num_restarts,
        max_iter = max_iter,
        tol_improve = tol_improve,
        step_tol = step_tol,
        step_sizes = step_sizes,
        seed = seed,
        initial_points = initial_points,
        uncertainty_scale_offset = uncertainty_scale_offset,
        uncertainty_scale_denom = uncertainty_scale_denom,
        verbose = verbose,
    )
    elapsed_sec = time() - t_start

    xi_unc = ascent_result.best_unc
    sum_xi = sum(xi_unc)
    all((-1e-7 <= v <= 1.0 + 1e-7) for v in xi_unc) ||
        error("Sanity check failed: xi outside [-1e-7, 1+1e-7]")
    sum_xi <= Gamma + 1e-6 ||
        error("Sanity check failed: sum(xi)=$(sum_xi) > Gamma+1e-6=$(Gamma + 1e-6)")

    return Dict{String, Any}(
        "objective" => ascent_result.best_obj,
        "objective_scaled" => ascent_result.best_obj,
        "Gamma" => Gamma,
        "xi_uncertainty" => xi_unc,
        "sum_xi_uncertainty" => sum_xi,
        "termination_status" => "LP_ASCENT_COMPLETED",
        "primal_status" => "FEASIBLE_POINT",
        "restart_solutions" => ascent_result.restart_solutions,
        "lp_ascent_stats" => Dict(
            "num_restarts" => num_restarts,
            "max_iter" => max_iter,
            "total_iters" => ascent_result.total_iters,
            "best_restart" => ascent_result.best_restart,
            "num_seed_points" => length(initial_points) + 1,
            "num_restart_solutions" => length(ascent_result.restart_solutions),
            "seed" => seed,
            "elapsed_sec" => elapsed_sec,
        ),
    )
end

"""
Evaluate DeepSet surrogate on a matrix of uncertainty scenarios (rows = scenarios).
"""
function evaluate_deepset_uncertainty_matrix(
    model,
    X_sample::Matrix{Float64},
    mx_sample::Vector{Float64},
    XI_base::Matrix{Float64},
    uncertainties::Matrix{Float64},
    j_unc::Int,
    active_Nxi::Int,
)
    Nxi = size(XI_base, 1)
    x_batch, mx_batch, mxi_batch = prepare_deepset_batches(X_sample, mx_sample, Nxi, active_Nxi)
    XI_work = Matrix{Float32}(XI_base)

    num_uncertainties = size(uncertainties, 1)
    outputs = Vector{Float64}(undef, num_uncertainties)

    @inbounds for s in 1:num_uncertainties
        xi_unc = Vector{Float64}(uncertainties[s, 1:active_Nxi])
        outputs[s] = evaluate_output_only(
            model,
            x_batch,
            mx_batch,
            mxi_batch,
            XI_work,
            xi_unc,
            j_unc,
            active_Nxi,
        )
    end

    idx = argmax(outputs)
    return Dict(
        "max_objective_value" => outputs[idx],
        "selected_uncertainty" => Vector{Float64}(uncertainties[idx, :]),
        "objective_values" => outputs,
    )
end

function feature_value_for_x(
    feat::String,
    i::Int,
    decision::Vector{Float64},
    f::Vector{Float64},
    p_bar::Vector{Float64},
    t::Vector{Float64},
    p_hat::Vector{Float64},
    w::Vector{Float64},
    C::Float64,
    gamma::Float64,
)
    if feat == "x"
        return decision[i]
    elseif feat == "f"
        return f[i]
    elseif feat == "p_bar"
        return p_bar[i]
    elseif feat == "t"
        return t[i]
    elseif feat == "p_hat"
        return p_hat[i]
    elseif feat == "w"
        return w[i]
    elseif feat == "original_capacity"
        return C
    elseif feat == "gamma"
        return gamma
    end
    error("Unsupported x feature '$feat' for DeepSet construction.")
end

function feature_value_for_xi(
    feat::String,
    i::Int,
    uncertainty_i::Float64,
    f::Vector{Float64},
    p_bar::Vector{Float64},
    t::Vector{Float64},
    p_hat::Vector{Float64},
    w::Vector{Float64},
    C::Float64,
    gamma::Float64,
)
    if feat == "uncertainty"
        return uncertainty_i
    elseif feat == "f"
        return f[i]
    elseif feat == "p_bar"
        return p_bar[i]
    elseif feat == "t"
        return t[i]
    elseif feat == "p_hat"
        return p_hat[i]
    elseif feat == "w"
        return w[i]
    elseif feat == "original_capacity"
        return C
    elseif feat == "gamma"
        return gamma
    end
    error("Unsupported xi feature '$feat' for DeepSet construction.")
end

"""
Build DeepSet X and XI_base matrices from instance parameters and a first-stage decision.
"""
function build_deepset_feature_matrices(
    artifacts,
    settings,
    decision::Vector{Float64},
    f::Vector{Float64},
    p_bar::Vector{Float64},
    t::Vector{Float64},
    p_hat::Vector{Float64},
    w::Vector{Float64},
    C::Float64,
    gamma::Float64;
    base_uncertainty::Union{Nothing, Vector{Float64}} = nothing,
)
    Nx = settings.Nx
    Nxi = settings.Nxi
    active_Nx = settings.active_Nx
    active_Nxi = settings.active_Nxi

    length(decision) >= active_Nx || error("Decision length is smaller than active_Nx.")
    n = length(f)
    n == length(p_bar) == length(t) == length(p_hat) == length(w) ||
        error("Instance vectors must have consistent lengths.")
    n >= active_Nx || error("Instance vectors are shorter than active_Nx.")
    n >= active_Nxi || error("Instance vectors are shorter than active_Nxi.")

    if base_uncertainty === nothing
        base_unc = zeros(Float64, active_Nxi)
    else
        length(base_uncertainty) >= active_Nxi ||
            error("base_uncertainty length is smaller than active_Nxi.")
        base_unc = base_uncertainty
    end

    X = zeros(Float64, Nx, artifacts.x_in_dim)
    XI = zeros(Float64, Nxi, artifacts.xi_in_dim)
    mx = zeros(Float64, Nx)

    for i in 1:active_Nx
        mx[i] = 1.0
        for (j, feat) in enumerate(artifacts.x_feature_order)
            X[i, j] = feature_value_for_x(feat, i, decision, f, p_bar, t, p_hat, w, C, gamma)
        end
    end

    for i in 1:active_Nxi
        ui = base_unc[i]
        for (j, feat) in enumerate(artifacts.xi_feature_order)
            XI[i, j] = feature_value_for_xi(feat, i, ui, f, p_bar, t, p_hat, w, C, gamma)
        end
    end

    return X, mx, XI
end

"""
Solve adversarial AP over the DeepSet surrogate using LP-ascent:
max yhat(X, XI)
s.t. X,mx fixed from sample JSON
     XI base features fixed except uncertainty column
     0 <= uncertainty_i <= 1
     sum_i uncertainty_i <= Gamma
"""
function solve_adversarial_ap_from_deepset_lp_ascent(
    config::Dict{String, String} = LP_ASCENT_ADV_CONFIG,
)
    args = lp_args_from_config(config)

    x_sample_json = get(args, "x_sample_json", "")
    isempty(x_sample_json) && error("LP_ASCENT_ADV_CONFIG['x_sample_json'] is required")

    gamma_str = get(args, "Gamma", "")
    isempty(gamma_str) && error("LP_ASCENT_ADV_CONFIG['Gamma'] is required")
    Gamma = parse_float(gamma_str, "Gamma")

    out_json = get(args, "out_json", joinpath(@__DIR__, "lp_ascent_adv_out.json"))
    out_full_XI = parse_bool(get(args, "out_full_XI", "false"))
    verbose = parse_bool(get(args, "verbose", "false"))

    ctx = build_deepset_lp_ascent_context(args)
    artifacts = ctx.artifacts
    settings = ctx.settings
    lp_settings = ctx.lp_settings

    x_json_path = normpath(x_sample_json)
    require_file(x_json_path, "x_sample_json")
    data = JSON.parsefile(x_json_path)

    X_sample = parse_matrix(data, "X", settings.Nx, artifacts.x_in_dim)
    mx_sample = parse_vector(data, "mx", settings.Nx)
    XI_base = parse_matrix(data, "XI_base", settings.Nxi, artifacts.xi_in_dim)

    out = solve_deepset_lp_ascent_from_arrays(
        ctx.model,
        X_sample,
        mx_sample,
        XI_base,
        ctx.j_unc,
        settings.active_Nxi,
        Gamma;
        num_restarts = lp_settings.num_restarts,
        max_iter = lp_settings.max_iter,
        tol_improve = lp_settings.tol_improve,
        step_tol = lp_settings.step_tol,
        step_sizes = lp_settings.step_sizes,
        seed = lp_settings.seed,
        verbose = verbose,
    )

    if out_full_XI
        XI_full = [Vector{Float64}(XI_base[i, :]) for i in 1:settings.Nxi]
        for i in 1:settings.active_Nxi
            XI_full[i][ctx.j_unc] = out["xi_uncertainty"][i]
        end
        out["XI_full"] = XI_full
    end

    mkpath(dirname(normpath(out_json)))
    open(out_json, "w") do io
        JSON.print(io, out, 4)
    end

    println("[LPA] objective = $(out["objective"])")
    println("[LPA] sum_xi = $(out["sum_xi_uncertainty"]) <= $(Gamma)")
    println("[LPA] output written to $(normpath(out_json))")

    return out
end

run_lp_ascent_from_config() = solve_adversarial_ap_from_deepset_lp_ascent(LP_ASCENT_ADV_CONFIG)

if abspath(PROGRAM_FILE) == @__FILE__
    run_lp_ascent_from_config()
end
