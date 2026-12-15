using Random
using JuMP
using Gurobi
using DataFrames
using CSV
using Dates

include(joinpath(@__DIR__, "instance_generator.jl"))

const CATEGORY_FOLDERS_V9 = Dict(
    :UN => "uncorrelated",
    :WC => "weakly_correlated",
    :ASC => "almost_strongly_correlated",
    :SC => "strongly_correlated",
)

function parse_int_list_v9(raw::AbstractString)
    values = [parse(Int, strip(token)) for token in split(raw, ",") if !isempty(strip(token))]
    isempty(values) && error("Expected at least one integer.")
    return values
end

function parse_float_list_v9(raw::AbstractString)
    values = [parse(Float64, strip(token)) for token in split(raw, ",") if !isempty(strip(token))]
    isempty(values) && error("Expected at least one float.")
    return values
end

function parse_symbol_list_v9(raw::AbstractString)
    values = [Symbol(uppercase(strip(token))) for token in split(raw, ",") if !isempty(strip(token))]
    isempty(values) && error("Expected at least one category.")
    for value in values
        haskey(CATEGORY_FOLDERS_V9, value) || error("Unknown category $(value).")
    end
    return values
end

function env_bool_v9(name::AbstractString, default::Bool)
    raw = lowercase(strip(get(ENV, name, string(default))))
    raw in ("1", "true", "yes") && return true
    raw in ("0", "false", "no") && return false
    error("$(name) must be true/false.")
end

uniform_v9(rng::AbstractRNG, low::Real, high::Real) = Float64(low) + (Float64(high) - Float64(low)) * rand(rng)

function uniform_vector_v9(rng::AbstractRNG, low::Real, high::Real, n::Int)
    return Float64[uniform_v9(rng, low, high) for _ in 1:n]
end

"""Sample the complete general KP instance law in Neur2RO ro/two_ro/kp.py."""
function sample_joint_instance_v9(
    seed::Int;
    sizes::Vector{Int},
    categories::Vector{Symbol},
    deltas::Vector{Float64},
    hs::Vector{Int},
    budget_factors::Vector{Float64},
    R::Int=1000,
    H::Int=100,
)
    rng = MersenneTwister(seed)
    n = rand(rng, sizes)
    category = rand(rng, categories)
    delta = rand(rng, deltas)
    h = rand(rng, hs)
    budget_factor = rand(rng, budget_factors)

    w = uniform_vector_v9(rng, 1.0, R, n)
    C = h / (H + 1) * sum(w)

    p_bar = zeros(Float64, n)
    if category == :UN
        p_bar .= uniform_vector_v9(rng, 1.0, R, n)
    elseif category == :WC
        for i in 1:n
            # Neur2RO does not clamp this rare negative lower endpoint.
            p_bar[i] = uniform_v9(rng, w[i] - R / 20, w[i] + R / 20)
        end
    elseif category == :ASC
        for i in 1:n
            p_bar[i] = uniform_v9(rng, w[i] + R / 10 - R / 1000, w[i] + R / 10 + R / 1000)
        end
    elseif category == :SC
        p_bar .= w .+ R / 10
    end

    degradation_factor = uniform_vector_v9(rng, (1 - delta) / 2, (1 + delta) / 2, n)
    p_hat = p_bar .* degradation_factor
    f = p_bar .* uniform_vector_v9(rng, 1.1, 1.5, n)

    t = zeros(Float64, n)
    if category == :UN
        for i in 1:n
            t[i] = uniform_v9(rng, 1.0, w[i])
        end
    elseif category == :WC
        for i in 1:n
            t[i] = uniform_v9(rng, 0.5 * p_hat[i] - R / 40, 0.5 * p_hat[i] + R / 40)
        end
    elseif category == :ASC
        for i in 1:n
            t[i] = uniform_v9(rng, 0.5 * p_hat[i] + w[i] / 10 - R / 1000, 0.5 * p_hat[i] + w[i] / 10 + R / 1000)
        end
    elseif category == :SC
        t .= 0.5 .* p_hat .+ w ./ 10
    end

    return (
        n=n,
        category=category,
        delta=delta,
        h=h,
        budget_factor=budget_factor,
        gamma=n * budget_factor,
        w=w,
        C=C,
        p_bar=p_bar,
        p_hat=p_hat,
        f=f,
        t=t,
    )
end

function sample_x_v9(rng::AbstractRNG, n::Int)
    probability_zero = rand(rng)
    return Float64[rand(rng) >= probability_zero ? 1.0 : 0.0 for _ in 1:n]
end

function sample_xi_v9(rng::AbstractRNG, n::Int, gamma::Float64)
    mass = uniform_v9(rng, 1.0 / gamma, gamma)
    raw = rand(rng, n)
    xi = mass .* raw ./ sum(raw)
    return xi, mass
end

expected_rows_v9(n_decisions::Int, n_scenarios::Int) = n_decisions * n_scenarios

function output_complete_v9(path::String, expected::Int)
    !isfile(path) && return false
    try
        return countlines(path) - 1 == expected
    catch
        return false
    end
end

function write_instance_v9(
    model_env::Gurobi.Env,
    output_path::String,
    global_instance_id::Int,
    instance_seed::Int,
    inst,
    n_decisions::Int,
    n_scenarios::Int,
    stream_offset::Int,
)
    x_rng = MersenneTwister(instance_seed + stream_offset + 1)
    xi_rng = MersenneTwister(instance_seed + stream_offset + 2)
    rows = Vector{NamedTuple}()
    sizehint!(rows, expected_rows_v9(n_decisions, n_scenarios))

    for decision_id in 1:n_decisions
        x = sample_x_v9(x_rng, inst.n)
        for scenario_id in 1:n_scenarios
            xi, sampled_mass = sample_xi_v9(xi_rng, inst.n, inst.gamma)
            ss_model = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(model_env)))
            set_optimizer_attribute(ss_model, "OutputFlag", 0)
            solved = second_stage(
                ss_model,
                x,
                inst.p_bar,
                inst.p_hat,
                inst.t,
                inst.f,
                inst.C,
                xi,
                inst.w,
            )
            push!(rows, (
                f=inst.f,
                first_stage_obj=solved["fs_objective_value"],
                uncertainty=xi,
                x=solved["x"],
                r=solved["r"],
                gamma_sampled=sampled_mass,
                second_stage_obj=solved["ss_objective_value"],
                uncertainty_min=minimum(xi),
                p_bar=inst.p_bar,
                Reduced_Capacity=inst.C,
                t=inst.t,
                p_hat=inst.p_hat,
                total_obj=solved["total_objective_value"],
                y=solved["y"],
                uncertainty_sum=sum(xi),
                original_capacity=inst.C,
                w=inst.w,
                uncertainty_max=maximum(xi),
                gamma_budget=inst.gamma,
                gamma=inst.gamma,
                seed=instance_seed,
                logical_instance=global_instance_id,
                decision_id=decision_id,
                scenario_id=scenario_id,
                category=String(inst.category),
                n_items=inst.n,
                h=inst.h,
                delta=inst.delta,
                budget_factor=inst.budget_factor,
                sampling_source="neur2ro_kp_joint_general_v9",
            ))
        end
    end

    mkpath(dirname(output_path))
    temporary = output_path * ".partial"
    CSV.write(temporary, DataFrame(rows))
    mv(temporary, output_path; force=true)
    return length(rows)
end

function main_v9()
    started = time()
    experiment_root = normpath(joinpath(@__DIR__, ".."))
    data_root = abspath(get(
        ENV,
        "V9_DATA_ROOT",
        joinpath(experiment_root, "data", "training_neur2ro_joint_v9_20260830"),
    ))
    sizes = parse_int_list_v9(get(ENV, "V9_INSTANCE_SIZES", "20,30,40,50,60,70,80"))
    categories = parse_symbol_list_v9(get(ENV, "V9_CATEGORIES", "UN,WC,ASC,SC"))
    deltas = parse_float_list_v9(get(ENV, "V9_DELTAS", "0.1,0.5,1.0"))
    hs = parse_int_list_v9(get(ENV, "V9_H_VALUES", "40,80"))
    budget_factors = parse_float_list_v9(get(ENV, "V9_BUDGET_FACTORS", "0.1,0.15,0.2"))
    lower_instance = parse(Int, get(ENV, "V9_LOWER_INSTANCE", "1"))
    upper_instance = parse(Int, get(ENV, "V9_UPPER_INSTANCE", "500"))
    n_decisions = parse(Int, get(ENV, "V9_NUM_DECISIONS", "10"))
    n_scenarios = parse(Int, get(ENV, "V9_NUM_SCENARIOS", "50"))
    base_seed = parse(Int, get(ENV, "V9_BASE_SEED", "7"))
    stream_offset = parse(Int, get(ENV, "V9_RNG_STREAM_OFFSET", "400000000"))
    shard_tag = strip(get(ENV, "V9_SHARD_TAG", ""))
    resume = env_bool_v9("V9_RESUME", true)
    lower_instance <= upper_instance || error("V9_LOWER_INSTANCE must be <= V9_UPPER_INSTANCE")

    mkpath(data_root)
    model_env = Gurobi.Env()
    expected = expected_rows_v9(n_decisions, n_scenarios)
    allocation = Vector{NamedTuple}()
    new_files = 0
    skipped_files = 0

    println("[V9] canonical Neur2RO joint-general KP data")
    println("[V9] root=$(data_root) instances=$(lower_instance):$(upper_instance)")
    println("[V9] sizes=$(sizes) categories=$(categories) decisions=$(n_decisions) scenarios=$(n_scenarios)")

    for global_id in lower_instance:upper_instance
        # Neur2RO calls sample_new_inst(cfg, seed=cfg.seed+i), with i starting at zero.
        instance_seed = base_seed + global_id - 1
        inst = sample_joint_instance_v9(
            instance_seed;
            sizes=sizes,
            categories=categories,
            deltas=deltas,
            hs=hs,
            budget_factors=budget_factors,
        )
        folder = joinpath(
            data_root,
            CATEGORY_FOLDERS_V9[inst.category],
            "size_$(inst.n)",
            "neur2ro_joint_v9",
        )
        output_path = joinpath(
            folder,
            "joint_instance_$(lpad(global_id, 4, '0'))_seed_$(instance_seed).csv",
        )
        push!(allocation, (
            logical_instance=global_id,
            seed=instance_seed,
            n_items=inst.n,
            category=String(inst.category),
            delta=inst.delta,
            h=inst.h,
            budget_factor=inst.budget_factor,
            gamma=inst.gamma,
            output_path=relpath(output_path, data_root),
        ))
        if resume && output_complete_v9(output_path, expected)
            skipped_files += 1
            println("[SKIP] instance=$(global_id) seed=$(instance_seed) size=$(inst.n) category=$(inst.category)")
            continue
        end
        row_count = write_instance_v9(
            model_env,
            output_path,
            global_id,
            instance_seed,
            inst,
            n_decisions,
            n_scenarios,
            stream_offset,
        )
        new_files += 1
        println("[DONE] instance=$(global_id) seed=$(instance_seed) size=$(inst.n) category=$(inst.category) rows=$(row_count)")
    end

    metadata_suffix = isempty(shard_tag) ? "" : "_$(shard_tag)"
    allocation_path = joinpath(data_root, "allocation_manifest$(metadata_suffix).csv")
    CSV.write(allocation_path, DataFrame(allocation))
    total_requested = upper_instance - lower_instance + 1
    open(joinpath(data_root, "RUN_INFO$(metadata_suffix).md"), "w") do io
        write(io, """# Knapsack V9 canonical Neur2RO joint data

Generated/updated: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))

- Requested global instances: $(lower_instance):$(upper_instance) ($(total_requested))
- Canonical seed rule: `seed = 7 + global_instance - 1`
- Joint laws: sizes $(sizes), categories $(categories), delta $(deltas), h $(hs), budget factors $(budget_factors)
- Per instance: $(n_decisions) random Bernoulli first-stage decisions
- Per decision: $(n_scenarios) fresh Neur2RO uncertainty draws
- Expected requested rows: $(total_requested * expected)
- Files newly generated in this invocation: $(new_files)
- Complete files resumed in this invocation: $(skipped_files)

This root is intentionally separate from V8. It reproduces Neur2RO's 500-instance
joint-general allocation instead of a balanced size/category grid. Validation and
model selection remain leakage-safe by holding out complete instances.
""")
    end
    println("[V9] complete new=$(new_files) skipped=$(skipped_files) elapsed=$(round(time()-started; digits=3))s")
end

main_v9()
