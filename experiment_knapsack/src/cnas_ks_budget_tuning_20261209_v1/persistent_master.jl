# This cache is owned by one CNAdapter and never enters the historical global
# V22_PERSISTENT_MASTER_STATE. The original builder remains the only builder.
mutable struct CNPersistentMasterCache
    owner_fingerprint::String
    state::Any
    local_ids::Dict{String,Int}
    coordinates::Dict{String,Vector{Float64}}
    bound_row::Any
    bound_value::Float64
    generation::Int
    completed_calls::Int
end

function cn_persistent_transition(a::CNAdapter, ids, L)
    requested=String.(collect(ids));wanted=Set(requested);i=a.instance;c=a.config
    length(requested)==length(wanted)&&!isempty(wanted)&&length(wanted)<=c.K ||
        error("invariant_violation: persistent master requested duplicate/empty/oversized active set")
    all(haskey(a.archive,id) for id in requested)||error("invariant_violation: persistent scenario absent from archive")
    isfinite(L)||L == -Inf||error("invariant_violation: invalid persistent lower bound")
    old=a.master_cache
    previous_ids=old===nothing ? String[] : sort!(collect(keys(old.local_ids)))
    previous_bound=old===nothing ? -Inf : old.bound_value
    previous_generation=old===nothing ? 0 : old.generation
    if old!==nothing
        old.owner_fingerprint==i.fingerprint||error("invariant_violation: persistent master crossed instance fingerprint")
        v22_same_instance(old.state,i.n,i.f,i.p_bar,i.t,i.p_hat,i.C,i.w)||
            error("invariant_violation: persistent master physical instance changed")
        (isfinite(previous_bound)&&(!isfinite(L)||L<previous_bound))&&
            error("invariant_violation: persistent historical floor decreased")
        for id in previous_ids
            haskey(a.archive,id)&&old.coordinates[id]==a.archive[id]||
                error("invariant_violation: installed scenario coordinates changed")
        end
    end
    retiring=old!==nothing&&!issubset(Set(previous_ids),wanted)
    retired_model_empty=false
    action=old===nothing ? "create" : retiring ? "rebuild_on_retirement" :
        Set(previous_ids)==wanted ? "retain" : "append"
    if retiring
        # Discard every old block before constructing the replacement; no
        # transient union master is installed and no stale variable survives.
        empty!(old.state.model)
        retired_model_empty=num_variables(old.state.model)==0&&
            num_constraints(old.state.model;count_variable_in_set_constraints=true)==0
        retired_model_empty||error("invariant_violation: retiring master did not empty")
        a.master_cache=nothing
    end
    if a.master_cache===nothing
        state=v22_new_persistent_master_state(a.env,i.n,i.f,i.p_bar,i.t,i.p_hat,i.C,i.w)
        a.master_cache=CNPersistentMasterCache(i.fingerprint,state,Dict{String,Int}(),
            Dict{String,Vector{Float64}}(),nothing,-Inf,previous_generation+1,0)
    end
    cache=a.master_cache
    added=sort!(collect(setdiff(wanted,Set(keys(cache.local_ids)))))
    for id in added
        index=length(cache.local_ids)+1
        v22_add_master_scenario!(cache.state,index,a.archive[id])||
            error("invariant_violation: persistent new index was already installed")
        cache.local_ids[id]=index;cache.coordinates[id]=copy(a.archive[id])
    end
    Set(keys(cache.local_ids))==wanted||error("invariant_violation: persistent active matrix contains stale blocks")
    row_action="absent"
    if isfinite(L)
        if cache.bound_row===nothing
            cache.bound_row=@constraint(cache.state.model,cache.state.mu>=L)
            row_action="add"
        else
            is_valid(cache.state.model,cache.bound_row)||error("invariant_violation: persistent floor row is stale")
            row_action=cache.bound_value==L ? "unchanged" : "update_rhs"
            cache.bound_value==L||set_normalized_rhs(cache.bound_row,L)
        end
    elseif cache.bound_row!==nothing
        error("invariant_violation: persistent finite floor cannot be removed")
    end
    cache.bound_value=Float64(L)
    warm_policy="fresh_original_partial_start"
    start_values_checked=0;start_values_cleared=0
    if action in ("retain","append")
        # Clear explicit starts so Gurobi may use the prior solution as its
        # automatic MIP start. This does not assert B&B-tree or cut retention.
        for variable in all_variables(cache.state.model)
            start_values_checked+=1
            if start_value(variable)!==nothing
                set_start_value(variable,nothing);start_values_cleared+=1
            end
        end
        warm_policy="automatic_previous_solution_new_variables_undefined"
    elseif a.last_x!==nothing
        # A replacement model has no retained optimizer solution. Preserve
        # the baseline's X plus zero-recourse partial start on that path.
        for j in 1:i.n;set_start_value(cache.state.X[j],a.last_x[j]);end
        for index in values(cache.local_ids),j in 1:i.n
            set_start_value(cache.state.y[index][j],0.0);set_start_value(cache.state.r[index][j],0.0)
        end
    end
    cache.completed_calls+=1
    transition=Dict{String,Any}("schema_version"=>"cnas_persistent_master_transition_v1",
        "owner_fingerprint"=>i.fingerprint,"action"=>action,"generation"=>cache.generation,
        "previous_generation"=>previous_generation,"previous_active"=>previous_ids,
        "requested_active"=>sort!(collect(wanted)),"added_active"=>added,
        "local_ids"=>copy(cache.local_ids),"bound_row_action"=>row_action,
        "previous_installed_bound"=>(isfinite(previous_bound) ? previous_bound : nothing),
        "installed_bound"=>(isfinite(L) ? L : nothing),"bound_rows"=>Int(cache.bound_row!==nothing),
        "retired_model_empty"=>retired_model_empty,"warm_start_policy"=>warm_policy,
        "native_solver_search_tree_retention_claimed"=>false,
        "start_values_checked"=>start_values_checked,"start_values_cleared"=>start_values_cleared)
    return cache.state,cache.local_ids,transition
end
