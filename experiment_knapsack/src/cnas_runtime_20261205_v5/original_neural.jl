using Random, JSON
using DataStructures: OrderedDict

# Load literal original search/portfolio functions, never the legacy driver.
function cn_source_function(path,name)
    source=replace(read(path,String),"\r\n"=>"\n")
    function find_definition(expression)
        if expression isa Expr && expression.head==:function
            signature=expression.args[1]
            while signature isa Expr && signature.head in (:where,:(::));signature=signature.args[1];end
            signature isa Expr && signature.head==:call && signature.args[1]==Symbol(name) && return expression
        elseif expression isa Expr
            for child in expression.args
                found=find_definition(child);found!==nothing&&return found
            end
        end
        return nothing
    end
    found=find_definition(Meta.parseall(source));found!==nothing&&return found
    error("original function not found: "*name)
end
const CN_V5_AP=joinpath(CN_KS_ROOT,"scripts","aro","gap_reduction_v5","adversarial_ap_lp_ascent_deepset_gapred.jl")
const CN_V7_AP=joinpath(CN_KS_ROOT,"scripts","aro","gap_reduction_fixedx_batchrestart_v7","adversarial_ap_lp_ascent_deepset_fixedx_batchrestart.jl")
const CN_PORTFOLIO=joinpath(CN_KS_ROOT,"scripts","aro","gap_reduction_v5","candidate_portfolio_oracle.jl")
for name in ("project_box_budget!","project_box_budget","sample_feasible_xi","solve_budget_lp_oracle","lp_ascent_key")
    Core.eval(@__MODULE__,cn_source_function(CN_V5_AP,name))
end
include(joinpath(CN_KS_ROOT,"scripts","aro","gap_reduction_v5","lp_ascent_restart_selection.jl"))
# Only the literal V7 run function is loaded. Its numerical primitives below
# transport the original evaluator outputs/gradients, preserving all search math.
Core.eval(@__MODULE__,cn_source_function(CN_V7_AP,"run_lp_ascent"))
function sanitize_budgeted_uncertainty(values::Vector{Float64},gamma::Float64)
    cleaned=clamp.(values,0.0,1.0);total=sum(cleaned)
    total>gamma && total>0 && (cleaned .*= gamma/total)
    return cleaned,maximum(abs.(cleaned.-values);init=0.0)
end
include(CN_PORTFOLIO)

Base.@kwdef mutable struct CNNeural
    io::Any
    instance::CNInstance
    deadline::CNDeadline
    raw_instance::Any
    prepared_x::Any=nothing
    preparation::Any=nothing
    events::Vector{Any}=Any[]
    reserve_seconds::Float64=0.0
end
function cn_rpc(neural::CNNeural,request)
    cn_require(neural.deadline,"original neural transport")
    cn_remaining(neural.deadline)>neural.reserve_seconds || throw(InterruptException())
    started=neural.deadline.clock()
    write(neural.io,JSON.json(request)*"\n");flush(neural.io)
    response=JSON.parse(readline(neural.io))
    push!(neural.events,Dict("phase"=>request["op"],"elapsed_seconds"=>neural.deadline.clock()-started,
        "worker_seconds"=>get(response,"elapsed_seconds",nothing),"remaining"=>cn_remaining(neural.deadline),
        "cooperative_overrun_seconds"=>max(0.0,neural.deadline.clock()-neural.deadline.ends)))
    response["ok"] || error("original neural worker: "*response["error"])
    return response["result"]
end
function cn_prepare!(neural,x)
    Tuple(x)==neural.prepared_x && return neural.preparation
    neural.preparation=cn_rpc(neural,Dict("op"=>"prepare","instance"=>neural.raw_instance,"x"=>x))
    neural.prepared_x=Tuple(x);return neural.preparation
end
function cn_rank(neural,x,ids,archive)
    cn_prepare!(neural,x)
    result=cn_rpc(neural,Dict("op"=>"outputs","points"=>[archive[id] for id in ids]))
    return Dict(id=>Float64(result["total_scores"][j]) for (j,id) in enumerate(ids))
end
struct CNRemoteEvaluator
    neural::CNNeural
end
function Base.getproperty(e::CNRemoteEvaluator,key::Symbol)
    key==:outputs_from_numpy && return points->Float64.(cn_rpc(getfield(e,:neural),Dict("op"=>"outputs","points"=>points))["scores"])
    return getfield(e,key)
end
py_array_to_vector64(values::Vector{Float64})=values
function uncertainty_matrices_batch(base::Matrix{Float32},points::Vector{Vector{Float64}},j::Int,n::Int,offset::Float64,span::Float64)
    return points
end
function evaluate_output_only(e::CNRemoteEvaluator,xb,mx,mi,base::Matrix{Float32},point::Vector{Float64},j::Int,n::Int,offset::Float64,span::Float64)
    return first(e.outputs_from_numpy([point]))
end
function evaluate_line_search_batch(e::CNRemoteEvaluator,base::Matrix{Float32},points::Vector{Vector{Float64}},j::Int,n::Int,offset::Float64,span::Float64)
    return e.outputs_from_numpy(points)
end
function evaluate_output_and_grad_unc_batch(e::CNRemoteEvaluator,base::Matrix{Float32},points::Vector{Vector{Float64}},j::Int,n::Int,offset::Float64,span::Float64)
    result=cn_rpc(e.neural,Dict("op"=>"gradients","points"=>points))
    return Float64.(result["scores"]),reduce(vcat,[reshape(Float64.(r),1,:) for r in result["gradients"]])
end
const CN_ORIGINAL_MASTER_START_LIMIT=16 # deployed primary fa4036c059db.settings
cn_original_search_seed(n,accepted_round)=20260312+n+accepted_round*1009
function cn_original_start_points(archive,archive_order,previous,worst,gamma)
    initial=Vector{Vector{Float64}}();seen=Set{String}()
    function add(u)
        key=join(round.(u;digits=8),",");key in seen && return false
        push!(seen,key);push!(initial,copy(u));return true
    end
    add(previous===nothing ? archive[worst] : previous)
    added=0
    for id in archive_order
        added>=CN_ORIGINAL_MASTER_START_LIMIT && break
        add(archive[id]) && (added+=1)
    end
    # The original solve_adversarial_budget_lp_ascent! sanitizes these after
    # the outer loop's rounded-key assembly, before the literal V7 projection.
    return [sanitize_budgeted_uncertainty(u,Float64(gamma))[1] for u in initial]
end
function cn_generate(neural,x,archive,archive_order,previous,worst,accepted_round)
    prep=cn_prepare!(neural,x);i=neural.instance
    initial=cn_original_start_points(archive,archive_order,previous,worst,i.gamma)
    base=reduce(vcat,[reshape(Float32.(r),1,:) for r in prep["base"]])
    out=run_lp_ascent(CNRemoteEvaluator(neural),nothing,nothing,nothing,base,Int(prep["column"]),i.n,i.gamma;
        num_restarts=100,max_iter=300,tol_improve=1e-8,step_tol=1e-12,step_sizes=[1.0,.9,.7,.5,.3],
        seed=cn_original_search_seed(i.n,accepted_round),initial_points=initial,uncertainty_scale_offset=Float64(prep["offset"]),
        uncertainty_scale_denom=Float64(prep["span"]),verbose=false)
    # Evaluate the original inverse scaler once for the final endpoint collection.
    points=[Float64.(r["xi_uncertainty"]) for r in out.restart_solutions]
    scores=cn_rpc(neural,Dict("op"=>"outputs","points"=>points))
    records=OrderedDict{String,Any}[]
    for (j,r) in enumerate(out.restart_solutions)
        push!(records,OrderedDict{String,Any}("uncertainty"=>points[j],"predicted_objective"=>Float64(scores["total_scores"][j]),
            "predicted_objective_scaled"=>Float64(r["objective"]),"source"=>"lp_ascent_restart","restart"=>Int(r["restart"]),
            "restart_iterations"=>Int(r["iters"])))
    end
    winner=findfirst(r->Int(r["restart"])==out.best_restart,records)
    return OrderedDict{String,Any}("restart_candidates"=>records,"selected_uncertainty"=>out.best_unc,
        "max_objective_value"=>records[winner]["predicted_objective"],"max_objective_value_scaled"=>out.best_obj,
        "lp_ascent_stats"=>Dict("best_restart"=>out.best_restart,"total_iters"=>out.total_iters),
        "initial_points"=>deepcopy(initial),"original_master_start_limit"=>CN_ORIGINAL_MASTER_START_LIMIT,
        "adversary_seed"=>cn_original_search_seed(i.n,accepted_round),
        "ap_start_source"=>previous===nothing ? "selected_discrete_mp_scenario_first_in_archive_order_on_endpoint_tie" : "previous_continuous_adversarial_solution",
        "original_search_source_sha256"=>bytes2hex(sha256(read(CN_V7_AP))))
end
