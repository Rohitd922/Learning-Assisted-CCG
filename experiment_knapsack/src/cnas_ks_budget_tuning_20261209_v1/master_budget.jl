# Per-adapter counters. Only original application-master optimize calls count.
function cn_master_budget_state(a::CNAdapter)
    Dict{String,Any}("total_master_budget"=>a.config.total_master_budget,
        "inner_master_budget"=>a.config.inner_master_budget,
        "total_used"=>a.actual_master_calls,"inner_used"=>a.invocation_master_calls,
        "invocation_id"=>a.master_invocation_id,
        "total_remaining"=>a.config.total_master_budget-a.actual_master_calls,
        "inner_remaining"=>a.config.inner_master_budget-a.invocation_master_calls)
end
function cn_begin_master_invocation!(a::CNAdapter)
    a.master_invocation_id+=1;a.invocation_master_calls=0
    state=cn_master_budget_state(a)
    push!(a.master_budget_invocations,deepcopy(state))
    return state
end
function cn_require_master_capacity(a::CNAdapter)
    a.actual_master_calls<a.config.total_master_budget||error("master_budget_exhausted: total_actual_master_limit")
    a.invocation_master_calls<a.config.inner_master_budget||error("master_budget_exhausted: invocation_actual_master_limit")
    nothing
end
function cn_commit_master_optimize!(a::CNAdapter,event)
    cn_require_master_capacity(a)
    a.actual_master_calls+=1;a.invocation_master_calls+=1
    event["application_master_optimize_started"]=true
    event["master_budget_state"]=cn_master_budget_state(a)
    return nothing
end
