include("controller.jl")
include("pricing.jl")
include("original_neural.jl")

function cn_admit!(a,order,point;source)
    checked=cn_uncertainty(a.instance,point;repair=true)
    fresh=!haskey(a.archive,checked.id)
    if fresh;a.archive[checked.id]=copy(checked.coordinates);push!(order,checked.id);end
    return checked.id,fresh,Dict("source"=>source,"scenario_id"=>checked.id,"coordinates"=>checked.coordinates,
        "repair_max"=>checked.repair_max,"new_admission"=>fresh)
end
function cn_candidate_verdict(endpoint,z,mu)
    endpoint["lower"]<=endpoint["upper"] || error("invariant_violation: search interval ordering")
    endpoint["lower"]>z+cn_delta(z)+mu && return "violation"
    endpoint["upper"]<=z+cn_delta(z) && return "satisfied"
    return "unresolved"
end
function cn_cached_original_discoveries(a,x,z,points,accepted_ids)
    i=a.instance;c=a.config;num=cn_numerics(i,c);records=Any[];seen=Set{String}()
    for point in points
        checked=cn_uncertainty(i,point;repair=true);checked.id in seen&&continue;push!(seen,checked.id)
        compatible=Any[]
        for precision in (0,1)
            key=(i.fingerprint,Tuple(x),Tuple(checked.coordinates),c.feasibility_tol,c.integrality_tol,precision,"original_fixed_recourse_v2")
            if haskey(a.recourse_cache,key)
                endpoint=a.recourse_cache[key]
                get(get(endpoint,"metadata",Dict()),"units",nothing)=="original_TOTAL_cost"&&push!(compatible,endpoint)
            end
        end
        isempty(compatible)&&continue
        lo=maximum(ep["lower"] for ep in compatible);hi=minimum(ep["upper"] for ep in compatible)
        lo<=hi||error("invariant_violation: incompatible exact-pair cached original endpoints")
        lo>z+cn_delta(z)+num.mu||continue
        checked.id in accepted_ids&&error("invariant_violation: cached original proof violates previously accepted archive level")
        push!(records,Dict("scenario_id"=>checked.id,"coordinates"=>checked.coordinates,"lower"=>lo,"upper"=>hi,
            "actual_z"=>z,"delta"=>cn_delta(z),"mu"=>num.mu,"source"=>"compatible_exact_pair_original_endpoint_cache_only",
            "rounded_search_key"=>join(round.(checked.coordinates;digits=8),",")))
    end
    return records
end
function cn_validate_portfolio!(a,selected,x,z;limit,admission_limit,source,evaluator=cn_recourse)
    length(selected)<=limit || error("invariant_violation: original unique evaluation quota")
    num=cn_numerics(a.instance,a.config);records=Any[];seen=Set{String}();refined=Set{String}()
    unresolved=false;interrupted=false
    for candidate in selected
        if cn_remaining(a.deadline)<=a.reserve_seconds;interrupted=true;break;end
        checked=cn_uncertainty(a.instance,candidate["uncertainty"];repair=true)
        checked.id in seen && continue
        push!(seen,checked.id)
        endpoint=try evaluator(a,x,checked.coordinates;role="candidate_validation") catch err
            if err isa InterruptException;interrupted=true;break;else;rethrow();end
        end
        verdict=cn_candidate_verdict(endpoint,z,num.mu)
        if verdict=="unresolved"
            push!(refined,checked.id)
            endpoint=try evaluator(a,x,checked.coordinates;refinement=1,role="candidate_refinement") catch err
                if err isa InterruptException;interrupted=true;endpoint;else;rethrow();end
            end
            verdict=cn_candidate_verdict(endpoint,z,num.mu)
        end
        unresolved|=verdict=="unresolved"
        if verdict=="violation"&&haskey(a.archive,checked.id)
            error("invariant_violation: previously admitted scenario violates accepted same-x level")
        end
        push!(records,Dict("scenario_id"=>checked.id,"coordinates"=>checked.coordinates,"repair_max"=>checked.repair_max,
            "endpoint"=>endpoint,"verdict"=>verdict,"source"=>source,"predicted_total_adverse_score"=>get(candidate,"predicted_objective",nothing),
            "violation_magnitude"=>verdict=="violation" ? endpoint["lower"]-z : 0.0))
        interrupted&&break
    end
    proved=[r for r in records if r["verdict"]=="violation"]
    sort!(proved;by=r->(-r["violation_magnitude"],-something(r["predicted_total_adverse_score"],-Inf),r["scenario_id"]))
    return Dict("evaluated"=>records,"selected_admissions"=>proved[1:min(admission_limit,length(proved))],
        "unique_evaluations"=>length(records),"unique_evaluation_attempts"=>length(seen),"refined_pairs"=>collect(refined),"unresolved"=>unresolved,
        "interrupted"=>interrupted,"complete_candidate_validation"=>!interrupted,
        "evaluation_limit"=>limit,"admission_limit"=>admission_limit,"source"=>source)
end
function cn_snapshot(handle)
    c=handle.controller
    return Dict{String,Any}("records"=>convert(Vector{Any},c.records),"accepted"=>convert(Vector{Any},c.accepted),
        "evaluated"=>convert(Vector{Any},c.evaluated),"historical_lower"=>Float64(c.bound),
        "max_rows"=>Int(c.max_rows),"max_variables"=>Int(c.max_variables),"times"=>convert(Dict{String,Any},c.times))
end

function cn_refresh_accepted(a,accepted,ids,version,L)
    accepted===nothing&&return nothing
    x=Int.(accepted["x"]);endpoints=Dict{String,Any}();i=a.instance;c=a.config
    for id in ids
        available=Any[]
        for refinement in (0,1)
            key=(i.fingerprint,Tuple(x),Tuple(a.archive[id]),c.feasibility_tol,c.integrality_tol,refinement,"original_fixed_recourse_v2")
            haskey(a.recourse_cache,key)&&push!(available,a.recourse_cache[key])
        end
        if isempty(available)&&cn_remaining(a.deadline)>0
            try;push!(available,cn_recourse(a,x,a.archive[id];role="final_current_pool_refresh"));catch err
                occursin("invariant_violation",sprint(showerror,err))&&rethrow()
            end
        end
        isempty(available)&&continue
        lo=maximum(ep["lower"] for ep in available);hi=minimum(ep["upper"] for ep in available)
        lo<=hi||error("invariant_violation: refreshed exact-pair endpoint contradiction")
        endpoints[id]=Dict("lower"=>lo,"upper"=>hi,"feasible"=>true,"exact_x"=>x,"exact_scenario"=>a.archive[id])
    end
    complete=length(endpoints)==length(ids)
    endpoint=complete ? maximum(ep["upper"] for ep in values(endpoints)) : nothing
    endpoint!==nothing&&isfinite(L)&&endpoint<L&&error("invariant_violation: current pool upper below retained lower")
    Dict("status"=>"evaluated","x"=>x,"pool_ids"=>ids,"pool_version"=>version,"coverage_ids"=>sort!(collect(keys(endpoints))),
        "complete"=>complete,"endpoints"=>endpoints,"endpoint"=>endpoint,"historical_lower"=>L,
        "gap"=>endpoint===nothing||!isfinite(L) ? nothing : endpoint-L,"accepted_for_current_pool"=>false,
        "scope"=>"complete_current_pool_only_when_complete_true; evaluation_does_not_reaccept_old_level")
end

"""The production outer loop has a shared monotonic deadline and At most five adversarial search handoffs.
Only actually accepted records enter the unchanged adversarial generator.
All candidate records are diagnostics unless explicitly admitted by a quota.
"""
function cn_run!(a::CNAdapter,handle,order;neural=nothing,generator=nothing,pricer=cn_price!,
                 episode=cn_episode,validator=cn_validate_portfolio!,refresher=cn_refresh_accepted,on_record=r->nothing)
    isempty(order)&&error("missing original initial block")
    all(haskey(a.archive,id) for id in order)||error("invalid archive order")
    initial_seed=unique(vcat(order[1:1],order[max(1,length(order)-1):end]))
    length(initial_seed)<=a.config.K || return Dict("status"=>"capacity_blocked","detail"=>"original initial seed cannot fit")
    states=Dict{Tuple,CNPricingState}();rounds=Any[];invocations=Any[];admissions=Any[]
    last_accepted=nothing;global_best=Dict{String,Any}("met"=>false);version=1;accepted_rounds=0
    accepted_master_records=0;closing_pending=false;closing_attempted=false;closing_complete=false
    closing_outcome=nothing
    incoming=Dict{String,Float64}();previous=nothing;rescue_uses=0;status="budget";detail=nothing
    a.global_check=bound->begin
        g=cn_global(bound,states)
        g
    end
    lower()=Float64(handle.controller.bound)
    function pricing_incomplete(accepted)
        accepted===nothing&&return false
        p=get(states,Tuple(Int.(accepted["x"])),nothing)
        p===nothing||cn_pricing_support(p,accepted["z"],cn_numerics(a.instance,a.config).mu)=="unresolved"
    end
    function pricing_for(accepted;reserve=false)
        x=Tuple(Int.(accepted["x"]));p=get!(states,x,CNPricingState(x=x,fingerprint=a.instance.fingerprint))
        a.reserve_seconds=0;neural!==nothing&&(neural.reserve_seconds=0)
        result=cn_timed(a,"pattern_pricing_inclusive",()->pricer(a,p,Float64(accepted["z"]);purpose="separation",warm=previous,
            lower_bound=lower(),on_update=()->get(a.global_check(lower()),"met",false)))
        if result["witness"]!==nothing && result["support"]=="witness"
            witness=result["witness"];id,fresh,record=cn_admit!(a,order,witness["scenario"];source="validated_pattern_pricing_witness")
            if !fresh
                id in accepted["pool_ids"]&&error("invariant_violation: pricing proved an accepted-pool scenario violates its level")
                # Same-round neural admission is already pending; it is not a
                # violation of the earlier accepted record's archive scope.
                return result
            end
            record["endpoint"]=witness["endpoint"];record["accepted_x"]=accepted["x"];record["accepted_z"]=accepted["z"]
            push!(admissions,record);incoming[id]=witness["endpoint"]["lower"]-accepted["z"];version+=1
        end
        return result
    end
    try
        while cn_remaining(a.deadline)>0
            global_best=a.global_check(lower())
            get(global_best,"met",false)&&(status="valid_full_domain_gap";break)
            if a.actual_master_calls>=a.config.total_master_budget
                status="master_budget_exhausted";detail="total_actual_master_limit";break
            end
            if last_accepted!==nothing&&pricing_incomplete(last_accepted)&&cn_remaining(a.deadline)<=5.0
                p=get(states,Tuple(Int.(last_accepted["x"])),nothing)
                if p===nothing || cn_pricing_support(p,last_accepted["z"],cn_numerics(a.instance,a.config).mu)=="unresolved"
                    result=pricing_for(last_accepted;reserve=true)
                    global_best=a.global_check(lower())
                    status=get(global_best,"met",false) ? "valid_full_domain_gap" : "budget"
                    detail="five_second_terminal_pricing_reserve";break
                end
                status="budget";break
            end
            # Reserve remains part of the SAME deadline; only this phase's
            # allocation ends earlier, and pricing may use the remaining 5s.
            a.reserve_seconds=pricing_incomplete(last_accepted) ? 5.0 : 0.0
            neural!==nothing&&(neural.reserve_seconds=a.reserve_seconds)
            ranking_x=last_accepted===nothing ? zeros(Int,a.instance.n) : Int.(last_accepted["x"])
            closing_pending&&(closing_attempted=true)
            outcome=cn_timed(a,"correction_inclusive",()->episode(handle,a,version,ranking_x;incoming=incoming,
                initial_active=isempty(invocations) ? initial_seed : nothing))
            outcome["outer_search_rounds_started"]=accepted_rounds
            outcome["closing_correction"]=closing_pending
            closing_pending&&(closing_outcome=deepcopy(outcome))
            push!(invocations,deepcopy(outcome));empty!(incoming);on_record(Dict("kind"=>"correction","outcome"=>outcome))
            if outcome["status"]=="valid_full_domain_gap"
                global_best=a.global_check(lower());status="valid_full_domain_gap";break
            end
            if outcome["status"]!="accepted_for_adversary"
                if outcome["status"]=="budget"&&last_accepted!==nothing&&cn_remaining(a.deadline)>0
                    result=pricing_for(last_accepted;reserve=true)
                end
                global_best=a.global_check(lower())
                status=outcome["status"]=="invariant_violation" ? "invariant_violation" :
                    get(global_best,"met",false) ? "valid_full_domain_gap" : outcome["status"]
                detail=get(outcome,"detail",nothing);break
            end
            last_accepted=deepcopy(outcome["last_accepted"]);accepted_master_records+=1
            closing_pending&&(closing_complete=true)
            a.reserve_seconds=pricing_incomplete(last_accepted) ? 5.0 : 0.0
            neural!==nothing&&(neural.reserve_seconds=a.reserve_seconds)
            global_best=a.global_check(lower());get(global_best,"met",false)&&(status="valid_full_domain_gap";break)
            if closing_pending
                status="iteration_limit";detail="five_adversarial_search_handoffs_completed; closing_original_pool_correction_accepted"
                break
            end
            accepted_rounds<CN_SEARCH_ROUND_LIMIT || error("invariant_violation: sixth adversarial handoff forbidden")
            if a.config.total_master_budget-a.actual_master_calls<1
                status="master_budget_exhausted";detail="no_actual_master_remaining_for_closing";break
            end
            if cn_remaining(a.deadline)<=5&&pricing_incomplete(last_accepted);continue;end
            x=Int.(last_accepted["x"]);z=Float64(last_accepted["z"])
            endpoints=last_accepted["endpoints"]
            worst=order[argmax([Float64(endpoints[id]["upper"]) for id in order])]
            search_budget=cn_master_budget_state(a)
            search_budget["total_remaining"]>=1||error("invariant_violation: adversarial handoff has no closing master reserve")
            accepted_rounds+=1
            generated=cn_timed(a,"neural_search_inclusive",()->generator===nothing ? cn_generate(neural,x,a.archive,order,previous,worst,accepted_rounds) : generator(x,z,a.archive,order,previous,worst,accepted_rounds))
            ordered=OrderedDict(j=>a.archive[id] for (j,id) in enumerate(order))
            selected=select_lp_ascent_portfolio(generated,ordered,previous,a.instance.gamma;exact_eval_limit=10,
                predicted_top_k=6,diverse_k=2,history_k=2,diversity_threshold=.10,dedup_digits=8)
            validation=cn_timed(a,"routine_validation_inclusive",()->validator(a,selected,x,z;limit=10,admission_limit=a.config.routine_admission_limit,source="routine"))
            selected_admissions=copy(validation["selected_admissions"]);supplementary=nothing
            if isempty(selected_admissions)&&rescue_uses<1&&cn_remaining(a.deadline)>=60
                rescue_uses+=1
                selected=select_lp_ascent_portfolio(generated,ordered,previous,a.instance.gamma;exact_eval_limit=108,
                    predicted_top_k=100,diverse_k=0,history_k=8,diversity_threshold=.10,dedup_digits=8)
                supplementary=cn_timed(a,"supplementary_validation_inclusive",()->validator(a,selected,x,z;limit=108,admission_limit=1,source="original_supplementary"))
                append!(selected_admissions,supplementary["selected_admissions"])
            end
            # Original rounded selection/RNG remain intact. Before a no-new
            # conclusion inspect this round's suppressed exact identities using
            # compatible ORIGINAL cached endpoints only, without extra solves.
            round_points=[Float64.(rec["uncertainty"]) for rec in get(generated,"restart_candidates",Any[])]
            push!(round_points,Float64.(generated["selected_uncertainty"]))
            previous!==nothing&&push!(round_points,Float64.(previous))
            append!(round_points,[a.archive[id] for id in order])
            # Process all pending validated admissions before any return.
            for record in selected_admissions
                id,fresh,admission=cn_admit!(a,order,record["coordinates"];source=record["source"])
                fresh || continue
                merge!(admission,record);push!(admissions,admission);incoming[id]=record["violation_magnitude"];version+=1
            end
            cached_discoveries=cn_cached_original_discoveries(a,x,z,round_points,Set(last_accepted["pool_ids"]))
            all_records=vcat(validation["evaluated"],supplementary===nothing ? Any[] : supplementary["evaluated"])
            largest=isempty(all_records) ? nothing : maximum(r["endpoint"]["upper"] for r in all_records)
            discrepancy=largest===nothing ? nothing : (largest-z)/max(1e-10,abs(largest),abs(z))
            triggers=String[]
            accepted_rounds%3==0&&push!(triggers,"periodic_third_accepted_round")
            (discrepancy===nothing || 0<discrepancy<=.001)&&push!(triggers,"small_positive_or_unavailable_original_discrepancy")
            isempty(incoming)&&push!(triggers,"before_no_new_violation_stop")
            price_result=isempty(triggers)||cn_remaining(a.deadline)<=0 ? nothing : pricing_for(last_accepted)
            pending_cached=[r for r in cached_discoveries if !haskey(a.archive,r["scenario_id"])]
            p=get(states,Tuple(x),nothing)
            if p!==nothing&&isfinite(p.upper)&&any(r["lower"]>p.upper+cn_numerics(a.instance,a.config).mu for r in cached_discoveries)
                error("invariant_violation: cached feasible-scenario lower bound exceeds full-domain pricing upper")
            end
            previous=Float64.(generated["selected_uncertainty"])
            grew=!isempty(incoming)
            round_record=Dict("accepted_round"=>accepted_rounds,"accepted_pool_version"=>last_accepted["pool_version"],
                "accepted_x"=>x,"actual_z"=>z,"master_budget_before_search"=>deepcopy(search_budget),"routine"=>validation,"supplementary"=>supplementary,"pricing_triggers"=>triggers,
                "pricing"=>price_result,"new_admissions"=>copy(incoming),"archive_size_after_search"=>length(order),
                "suppressed_cached_original_violations"=>pending_cached,
                "remaining"=>cn_remaining(a.deadline),"outer_max_iterations"=>CN_SEARCH_ROUND_LIMIT)
            push!(rounds,round_record);on_record(Dict("kind"=>"outer_round","round"=>round_record))
            global_best=a.global_check(lower())
            get(global_best,"met",false)&&(status="valid_full_domain_gap";break)
            if accepted_rounds>=CN_SEARCH_ROUND_LIMIT
                if grew
                    closing_pending=true
                    continue
                end
                status=cn_remaining(a.deadline)>0 ? "iteration_limit" : "budget"
                detail="five_adversarial_search_handoffs_completed; no_closing_archive_growth"
                break
            end
            if grew;continue;end
            cn_remaining(a.deadline)>0 || (status="budget";break)
            unresolved=validation["unresolved"]||(supplementary!==nothing&&supplementary["unresolved"])||!isempty(pending_cached)
            if price_result===nothing||price_result["support"]!="no_violation"
                status=unresolved ? "search_unresolved" : "pricing_unresolved";break
            end
            if unresolved;status="search_unresolved";break;end
            status="no_new_violation_found_by_search";break
        end
    catch err
        message=sprint(showerror,err)
        status=occursin("invariant_violation",message) ? "invariant_violation" : err isa InterruptException ? "budget" : "execution_error"
        detail=message
        # Final reserve may be entered after a cooperative search interruption.
        if status=="budget"&&last_accepted!==nothing&&cn_remaining(a.deadline)>0
            try
                result=pricing_for(last_accepted;reserve=true)
            catch final_error
                finalmessage=sprint(showerror,final_error)
                occursin("invariant_violation",finalmessage)&&(status="invariant_violation";detail=finalmessage)
            end
        end
        if status!="invariant_violation"
            try;global_best=a.global_check(lower());get(global_best,"met",false)&&(status="valid_full_domain_gap");catch;end
        end
    end
    current_ids=sort!(collect(keys(a.archive)))
    accepted_current=last_accepted!==nothing&&Set(last_accepted["pool_ids"])==Set(current_ids)&&get(last_accepted,"eligible",false)===true&&get(last_accepted,"audit_pass",false)===true&&get(last_accepted,"complete",false)===true
    budget_stop_reason=nothing
    if status in ("master_budget_exhausted","inner_budget_exhausted","budget")&&!accepted_current
        budget_stop_reason=Dict("status"=>status,"detail"=>detail,"previous_accepted_scope_retained_as_diagnostic"=>true)
        status="budget_unresolved"
    end
    primary=status=="valid_full_domain_gap" ? get(global_best,"x",nothing) : status=="budget_unresolved" ? nothing : last_accepted===nothing ? nothing : last_accepted["x"]
    snapshot=cn_snapshot(handle)
    refreshed=nothing;refresh_not_performed_reason=nothing
    if status=="valid_full_domain_gap"
        # The verified full-domain criterion terminates numerical work NOW.
        # Do not audit the last accepted decision (which may differ from the
        # associated best global return) merely to enrich final diagnostics.
        refresh_not_performed_reason="not_performed_after_verified_global_stop"
    else
        try
            a.reserve_seconds=0
            refreshed=cn_timed(a,"final_current_pool_refresh_inclusive",()->refresher(a,last_accepted,current_ids,version,lower()))
        catch err
            if occursin("invariant_violation",sprint(showerror,err));status="invariant_violation";detail=sprint(showerror,err);end
        end
    end
    status=="invariant_violation"&&(primary=last_accepted===nothing ? nothing : last_accepted["x"])
    return Dict{String,Any}("schema_version"=>2,"application"=>"ks","status"=>status,"detail"=>detail,
        "instance_id"=>a.instance.id,"instance_fingerprint"=>a.instance.fingerprint,"primary_decision"=>primary,
        "primary_selection_policy"=>status=="valid_full_domain_gap" ? "associated_best_valid_full_domain_upper_decision" : status=="budget_unresolved" ? "no_current_pool_accepted_budget_return" : "last_actually_accepted_decision",
        "budget_policy"=>cn_budget_policy(a.config.budget_arm),"master_budget_state"=>cn_master_budget_state(a),
        "master_budget_invocations"=>deepcopy(a.master_budget_invocations),"budget_stop_reason"=>budget_stop_reason,
        "last_accepted"=>last_accepted,"accepted_for_current_pool"=>accepted_current,"global_gap"=>global_best,
        "current_pool_evaluated_candidate"=>refreshed,"current_pool_evaluation_complete"=>refreshed!==nothing&&refreshed["complete"],
        "current_pool_evaluation_not_performed_reason"=>refresh_not_performed_reason,
        "pool_certificate_scope"=>"immutable_last_accepted_actual_pool; separate_current_pool_evaluation",
        "current_pool_ids"=>current_ids,"pool_version"=>version,"archive"=>deepcopy(a.archive),"archive_order"=>copy(order),
        "pending_uninstalled_scenarios"=>setdiff(current_ids,String.(collect(handle.controller.active))),
        "outer_rounds"=>rounds,"accepted_outer_rounds"=>accepted_rounds,"outer_max_iterations"=>CN_SEARCH_ROUND_LIMIT,
        "outer_search_rounds_started"=>accepted_rounds,"accepted_master_records"=>accepted_master_records,
        "closing_correction_pending"=>closing_pending,"closing_correction_attempted"=>closing_attempted,
        "closing_correction_complete"=>closing_complete,"closing_correction_outcome"=>closing_outcome,
        "strict_invocations"=>invocations,"all_controller_records"=>snapshot,"native_optimize_events"=>deepcopy(a.events),
        "admission_records"=>admissions,"neural_events"=>neural===nothing ? nothing : deepcopy(neural.events),
        "full_domain_pricing_states"=>[Dict("x"=>collect(p.x),"fingerprint"=>p.fingerprint,
            "decision_id"=>cn_hash((p.fingerprint,p.x)),"lower"=>p.lower,"upper"=>p.upper,
            "robust_feasible"=>p.robust_feasible,"upper_provenance"=>p.upper_provenance,"calls"=>p.calls,
            "witness"=>deepcopy(p.witness),"pattern_count"=>length(p.patterns),"records"=>deepcopy(p.records)) for p in values(states)],
        "reference_scale"=>a.config.reference_scale,"scale_source"=>a.config.scale_source,"epsilon_pool"=>cn_epsilon(a.config),
        "dimensions"=>cn_dimensions(a.instance,a.config),"numerical_contract"=>cn_numerics(a.instance,a.config),
        "component_seconds"=>deepcopy(a.timings),"timing_nesting"=>"correction/neural_search/routine_validation/supplementary_validation/pattern_pricing/final_refresh are disjoint outer phases; solver_* and shared-controller timings are nested and must not be summed with parents",
        "online_limit_seconds"=>a.deadline.configured_seconds,"effective_deadline_span_seconds"=>a.deadline.ends-a.deadline.started,
        "online_started_ns"=>a.deadline.started_ns,"online_deadline_ns"=>a.deadline.deadline_ns,
        "implementation_source_version"=>"cnas_ks_budget_tuning_20261209_v1","online_elapsed_seconds"=>a.deadline.clock()-a.deadline.started,
        "lower_target"=>a.config.lower_target,"block_cap"=>a.config.K,"minmax_band"=>[a.config.lower_target,a.config.K],
        "accuracy_policy"=>cn_accuracy_policy(),
        "pool_gap_required_for_handoff"=>false,
        "band_events"=>pycall(handle.bridge.band_records,PyAny,handle.controller),
        "cooperative_overrun_seconds"=>max(0.0,a.deadline.clock()-a.deadline.ends))
end
