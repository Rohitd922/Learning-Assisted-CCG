using DataStructures: OrderedDict
using LinearAlgebra

function portfolio_uncertainty_key(values; digits::Int = 8)
    return join(round.(Float64.(values); digits = digits), ",")
end

function portfolio_decision_key(values)
    return join(Int.(Float64.(values) .>= 0.5), "")
end

"""
Return exact-evaluated portfolio records that can add a new violated master cut.

The tolerance is relative to the largest exact candidate value and the current
restricted-master value. Active and previously added uncertainties are removed
with the same rounded key used by the CCG loop. Candidate order is preserved,
so an exact-reranked input remains ordered from strongest to weakest.
"""
function select_actionable_portfolio_records(
    candidate_records,
    master_iteration_value::Float64,
    relative_tolerance::Float64,
    active_uncertainty_keys::Set{String},
    seen_uncertainty_keys::Set{String};
    cut_limit::Int,
    dedup_digits::Int = 8,
)
    relative_tolerance >= 0.0 || error("Portfolio relative tolerance must be nonnegative.")
    cut_limit >= 0 || error("Portfolio cut limit must be nonnegative.")
    cut_limit == 0 && return OrderedDict{String, Any}[]
    isempty(candidate_records) && return OrderedDict{String, Any}[]

    reference_objective =
        maximum(Float64(record["exact_objective"]) for record in candidate_records)
    violation_tolerance = relative_tolerance *
        max(abs(reference_objective), abs(master_iteration_value), 1e-10)
    occupied_keys = copy(active_uncertainty_keys)
    selected = OrderedDict{String, Any}[]

    for record in candidate_records
        length(selected) >= cut_limit && break
        exact_objective = Float64(record["exact_objective"])
        exact_objective > master_iteration_value + violation_tolerance || continue
        uncertainty_key = portfolio_uncertainty_key(
            record["uncertainty"];
            digits = dedup_digits,
        )
        uncertainty_key in occupied_keys && continue
        uncertainty_key in seen_uncertainty_keys && continue
        push!(selected, record)
        push!(occupied_keys, uncertainty_key)
    end

    return selected
end

function adaptive_rescue_available(
    enabled::Bool,
    uses::Int,
    max_uses::Int,
    remaining_seconds::Float64,
    minimum_remaining_seconds::Float64,
)
    uses >= 0 || error("Adaptive rescue uses must be nonnegative.")
    max_uses >= 0 || error("Adaptive rescue max uses must be nonnegative.")
    minimum_remaining_seconds >= 0.0 ||
        error("Adaptive rescue minimum remaining time must be nonnegative.")
    return enabled && uses < max_uses && remaining_seconds >= minimum_remaining_seconds
end

function adaptive_rescue_followup_stop_reason(
    enabled::Bool,
    rescue_uses::Int,
    rescue_used_this_iteration::Bool,
    followup_iterations::Int,
    maximum_followup_iterations::Int,
    stagnation_threshold_reached::Bool,
)
    followup_iterations >= 0 ||
        error("Adaptive rescue follow-up iterations must be nonnegative.")
    maximum_followup_iterations > 0 ||
        error("Adaptive rescue maximum follow-up iterations must be positive.")
    if !enabled || rescue_uses <= 0 || rescue_used_this_iteration
        return nothing
    elseif stagnation_threshold_reached
        return "adaptive_rescue_followup_stagnation"
    elseif followup_iterations >= maximum_followup_iterations
        return "adaptive_rescue_followup_iteration_limit"
    end
    return nothing
end

function portfolio_normalized_l1_distance(a, b, gamma::Float64)
    length(a) == length(b) || error("Portfolio distance requires equal-length vectors.")
    return sum(abs.(Float64.(a) .- Float64.(b))) / max(gamma, 1.0)
end

function make_portfolio_candidate(
    uncertainty,
    source::String,
    gamma::Float64;
    predicted_objective = nothing,
    predicted_objective_scaled = nothing,
    restart = nothing,
    restart_iterations = nothing,
)
    cleaned, adjustment = sanitize_budgeted_uncertainty(Float64.(uncertainty), gamma)
    all(isfinite, cleaned) || error("Portfolio candidate contains a non-finite value.")
    sum(cleaned) <= gamma + 1e-7 ||
        error("Portfolio candidate violates budget after sanitization.")

    return OrderedDict{String, Any}(
        "uncertainty" => cleaned,
        "source" => source,
        "predicted_objective" => predicted_objective,
        "predicted_objective_scaled" => predicted_objective_scaled,
        "restart" => restart,
        "restart_iterations" => restart_iterations,
        "sanitization_max_adjustment" => adjustment,
    )
end

function push_unique_portfolio_candidate!(
    destination::Vector{OrderedDict{String, Any}},
    seen::Set{String},
    candidate::OrderedDict{String, Any};
    dedup_digits::Int,
    exact_eval_limit::Int,
)
    length(destination) >= exact_eval_limit && return false
    key = portfolio_uncertainty_key(candidate["uncertainty"]; digits = dedup_digits)
    key in seen && return false
    push!(seen, key)
    push!(destination, candidate)
    return true
end

function candidate_minimum_distance(
    candidate::OrderedDict{String, Any},
    selected::Vector{OrderedDict{String, Any}},
    gamma::Float64,
)
    isempty(selected) && return Inf
    return minimum(
        portfolio_normalized_l1_distance(
            candidate["uncertainty"],
            existing["uncertainty"],
            gamma,
        ) for existing in selected
    )
end

"""
Select a deterministic LP-ascent candidate portfolio.

The original LP-ascent winner is always first, so `exact_eval_limit=1` is a
compatibility path. Additional slots are filled by predicted score, diversity,
recent history/master scenarios, and finally predicted score again.
"""
function select_lp_ascent_portfolio(
    second_stage_result,
    master_uncertainty_dict,
    previous_adversarial_uncertainty,
    gamma::Float64;
    exact_eval_limit::Int = 10,
    predicted_top_k::Int = 6,
    diverse_k::Int = 2,
    history_k::Int = 2,
    diversity_threshold::Float64 = 0.10,
    dedup_digits::Int = 8,
)
    exact_eval_limit > 0 || error("Portfolio exact-evaluation limit must be positive.")
    predicted_top_k >= 0 || error("Portfolio predicted-top quota must be nonnegative.")
    diverse_k >= 0 || error("Portfolio diverse quota must be nonnegative.")
    history_k >= 0 || error("Portfolio history quota must be nonnegative.")
    diversity_threshold >= 0.0 || error("Portfolio diversity threshold must be nonnegative.")

    restart_candidates = OrderedDict{String, Any}[]
    for raw in get(second_stage_result, "restart_candidates", Any[])
        push!(
            restart_candidates,
            make_portfolio_candidate(
                raw["uncertainty"],
                String(get(raw, "source", "lp_ascent_restart")),
                gamma;
                predicted_objective = get(raw, "predicted_objective", nothing),
                predicted_objective_scaled = get(raw, "predicted_objective_scaled", nothing),
                restart = get(raw, "restart", nothing),
                restart_iterations = get(raw, "restart_iterations", nothing),
            ),
        )
    end
    sort!(
        restart_candidates;
        by = rec -> (
            get(rec, "predicted_objective_scaled", nothing) === nothing ? -Inf :
            Float64(rec["predicted_objective_scaled"]),
            -Int(something(get(rec, "restart", nothing), typemax(Int))),
        ),
        rev = true,
    )

    original_winner = make_portfolio_candidate(
        second_stage_result["selected_uncertainty"],
        "lp_ascent_predicted_winner",
        gamma;
        predicted_objective = get(second_stage_result, "max_objective_value", nothing),
        predicted_objective_scaled = get(second_stage_result, "max_objective_value_scaled", nothing),
        restart = get(get(second_stage_result, "lp_ascent_stats", Dict()), "best_restart", nothing),
    )

    selected = OrderedDict{String, Any}[]
    seen = Set{String}()
    push_unique_portfolio_candidate!(
        selected,
        seen,
        original_winner;
        dedup_digits = dedup_digits,
        exact_eval_limit = exact_eval_limit,
    )

    predicted_added = 1
    for candidate in restart_candidates
        predicted_added >= predicted_top_k && break
        if push_unique_portfolio_candidate!(
            selected,
            seen,
            candidate;
            dedup_digits = dedup_digits,
            exact_eval_limit = exact_eval_limit,
        )
            predicted_added += 1
        end
    end

    diverse_added = 0
    while diverse_added < diverse_k && length(selected) < exact_eval_limit
        best_candidate = nothing
        best_distance = -Inf
        best_score = -Inf
        for candidate in restart_candidates
            key = portfolio_uncertainty_key(candidate["uncertainty"]; digits = dedup_digits)
            key in seen && continue
            distance = candidate_minimum_distance(candidate, selected, gamma)
            distance + 1e-12 < diversity_threshold && continue
            score = get(candidate, "predicted_objective_scaled", nothing)
            score_value = score === nothing ? -Inf : Float64(score)
            if distance > best_distance + 1e-12 ||
               (isapprox(distance, best_distance; atol = 1e-12) && score_value > best_score)
                best_candidate = candidate
                best_distance = distance
                best_score = score_value
            end
        end
        best_candidate === nothing && break
        push_unique_portfolio_candidate!(
            selected,
            seen,
            best_candidate;
            dedup_digits = dedup_digits,
            exact_eval_limit = exact_eval_limit,
        )
        diverse_added += 1
    end

    history_candidates = OrderedDict{String, Any}[]
    if previous_adversarial_uncertainty !== nothing
        push!(
            history_candidates,
            make_portfolio_candidate(
                previous_adversarial_uncertainty,
                "previous_adversarial_solution",
                gamma,
            ),
        )
    end
    for uncertainty in reverse(collect(values(master_uncertainty_dict)))
        push!(
            history_candidates,
            make_portfolio_candidate(uncertainty, "active_master_scenario", gamma),
        )
    end

    history_added = 0
    for candidate in history_candidates
        history_added >= history_k && break
        if push_unique_portfolio_candidate!(
            selected,
            seen,
            candidate;
            dedup_digits = dedup_digits,
            exact_eval_limit = exact_eval_limit,
        )
            history_added += 1
        end
    end

    for candidate in restart_candidates
        length(selected) >= exact_eval_limit && break
        push_unique_portfolio_candidate!(
            selected,
            seen,
            candidate;
            dedup_digits = dedup_digits,
            exact_eval_limit = exact_eval_limit,
        )
    end

    return selected
end

"""
Exact-evaluate and rerank a selected candidate portfolio.

The returned best value is the maximum exact value over the evaluated finite
portfolio. It is not a certified upper bound on the continuous adversarial
problem.
"""
function exact_rerank_lp_ascent_portfolio(
    adversarial_single_env,
    first_stage_decision,
    selected_candidates::Vector{OrderedDict{String, Any}},
    exact_value_cache::Dict{Tuple{String, String}, Float64},
    instance_size::Int,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w;
    dedup_digits::Int = 8,
)
    isempty(selected_candidates) && error("Cannot exact-rerank an empty portfolio.")

    decision_key = portfolio_decision_key(first_stage_decision)
    evaluated = OrderedDict{String, Any}[]
    cache_hits = 0
    started = time()

    for (predicted_rank, candidate) in enumerate(selected_candidates)
        uncertainty = Float64.(candidate["uncertainty"])
        uncertainty_key = portfolio_uncertainty_key(uncertainty; digits = dedup_digits)
        cache_key = (decision_key, uncertainty_key)
        exact_value = if haskey(exact_value_cache, cache_key)
            cache_hits += 1
            exact_value_cache[cache_key]
        else
            value = Float64(
                solve_fixed_first_stage(
                    adversarial_single_env,
                    first_stage_decision,
                    uncertainty,
                    instance_size,
                    f,
                    p_bar,
                    t,
                    p_hat,
                    C,
                    w,
                ),
            )
            isfinite(value) || error("Exact portfolio evaluation returned a non-finite value.")
            exact_value_cache[cache_key] = value
            value
        end

        record = copy(candidate)
        record["uncertainty_key"] = uncertainty_key
        record["predicted_portfolio_rank"] = predicted_rank
        record["exact_objective"] = exact_value
        push!(evaluated, record)
    end

    original_winner_exact = Float64(evaluated[1]["exact_objective"])
    sort!(
        evaluated;
        by = rec -> (Float64(rec["exact_objective"]), String(rec["uncertainty_key"])),
        rev = true,
    )
    for (exact_rank, record) in enumerate(evaluated)
        record["exact_rank"] = exact_rank
    end

    best = evaluated[1]
    return OrderedDict{String, Any}(
        "selected_uncertainty" => Float64.(best["uncertainty"]),
        "best_exact_objective" => Float64(best["exact_objective"]),
        "best_candidate_source" => String(best["source"]),
        "original_winner_exact_objective" => original_winner_exact,
        "exact_gain_over_original_winner" =>
            Float64(best["exact_objective"]) - original_winner_exact,
        "candidate_count" => length(evaluated),
        "cache_hits" => cache_hits,
        "exact_evaluation_seconds" => time() - started,
        "candidate_results" => evaluated,
        "adversarial_oracle_certified" => false,
    )
end


"""
Build the explicit V5 solution-selection record from a broad exact rerank of
LP-ascent endpoints for the terminal master decision.

The selected value is still heuristic over a finite candidate portfolio. It is
therefore never labeled as a robust upper bound or a certified gap.
"""
function build_terminal_audit_selection(
    terminal_first_stage_decision,
    audit_result;
    historical_minimum_objective::Float64,
    current_portfolio_objective::Float64,
    restricted_master_value::Float64,
    top_candidate_limit::Int = 10,
)
    isempty(terminal_first_stage_decision) &&
        error("Terminal first-stage decision cannot be empty.")
    top_candidate_limit >= 0 || error("Terminal audit top-candidate limit must be nonnegative.")

    selected_objective = Float64(audit_result["best_exact_objective"])
    isfinite(selected_objective) || error("Terminal audit objective must be finite.")
    candidate_results = audit_result["candidate_results"]
    candidate_count = Int(audit_result["candidate_count"])
    candidate_count == length(candidate_results) ||
        error("Terminal audit candidate-count mismatch.")
    candidate_count > 0 || error("Terminal audit requires at least one candidate.")

    gap_denominator = max(
        abs(selected_objective),
        abs(restricted_master_value),
        1e-10,
    )
    gap_signed = (selected_objective - restricted_master_value) / gap_denominator
    keep_count = min(top_candidate_limit, candidate_count)

    return OrderedDict{String, Any}(
        "solution_selection_policy" => "terminal_incumbent_broad_exact_rerank",
        "recommended_objective_field" => "selected_candidate_objective",
        "selected_candidate_objective" => selected_objective,
        "selected_candidate_first_stage_decision" =>
            copy(Float64.(terminal_first_stage_decision)),
        "selected_candidate_uncertainty" =>
            copy(Float64.(audit_result["selected_uncertainty"])),
        "selected_candidate_objective_semantics" =>
            "maximum exact fixed-x value over finite terminal LP-ascent portfolio",
        "selected_candidate_adversarial_oracle_certified" => false,
        "selected_candidate_robust_upper_bound" => nothing,
        "selected_candidate_certified_optimality_gap" => nothing,
        "selected_candidate_heuristic_gap_signed" => gap_signed,
        "selected_candidate_heuristic_gap" => abs(gap_signed),
        "historical_minimum_uncertified_objective" => historical_minimum_objective,
        "terminal_standard_portfolio_objective" => current_portfolio_objective,
        "terminal_audit_delta_over_historical_minimum" =>
            selected_objective - historical_minimum_objective,
        "terminal_audit_delta_over_standard_portfolio" =>
            selected_objective - current_portfolio_objective,
        "terminal_audit_candidate_count" => candidate_count,
        "terminal_audit_cache_hits" => Int(audit_result["cache_hits"]),
        "terminal_audit_exact_evaluation_seconds" =>
            Float64(audit_result["exact_evaluation_seconds"]),
        "terminal_audit_best_candidate_source" =>
            String(audit_result["best_candidate_source"]),
        "terminal_audit_original_winner_exact_objective" =>
            Float64(audit_result["original_winner_exact_objective"]),
        "terminal_audit_exact_gain_over_original_winner" =>
            Float64(audit_result["exact_gain_over_original_winner"]),
        "terminal_audit_top_candidates" =>
            [copy(candidate_results[i]) for i in 1:keep_count],
    )
end
