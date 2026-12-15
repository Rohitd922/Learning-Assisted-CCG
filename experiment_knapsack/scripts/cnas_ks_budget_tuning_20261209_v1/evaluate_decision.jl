# Common 60-second KS posthoc evaluator. Uses the same original recourse and
# pattern-generation bounds; it does not launch an application scenario master.
using JSON, SHA, Dates
include(joinpath(@__DIR__,"..","..","src","cnas_ks_budget_tuning_20261209_v1","clock.jl"))
const CN_POSTHOC_PROCESS_STARTED=cn_now()
include("entry.jl")
length(ARGS)==3||error("Usage: evaluate_decision.jl instance.json decision.json NEW_OUTPUT.json")
ispath(ARGS[3])&&error("Immutable common-evaluation output exists")
deadline=CNDeadline(60.)
raw=JSON.parsefile(ARGS[1]);decision=JSON.parsefile(ARGS[2]);x=Int.(decision isa AbstractDict ? decision["x"] : decision)
i=CNInstance(raw["instance_id"],raw["data"])
config=CNConfig(K=32,lower_target=16,reference_scale=Float64(get(raw,"reference_scale",cn_fallback_scale(i))),
    scale_source=String(get(raw,"scale_source","conservative_total_coefficient_upper_absolute_sum")))
a=CNAdapter(instance=i,config=config,deadline=deadline,env=Gurobi.Env(Dict{String,Any}("Threads"=>1)),ranker=(x,ids)->error("Posthoc scoring is not used"))
p=CNPricingState(x=Tuple(x),fingerprint=i.fingerprint)
result=try cn_price!(a,p,NaN;purpose="evaluation") catch err
    err isa InterruptException||rethrow()
    cn_price_result(p,i,NaN,cn_numerics(i,config).mu,"evaluation","budget")
end
result["schema_version"]=2;result["instance_id"]=i.id;result["scope"]="full_continuous_original_uncertainty_set_conditional_numerical_bounds"
result["problem_fingerprint"]=i.fingerprint
result["uncertainty_domain"]=Dict("n"=>i.n,"lower"=>0.,"upper"=>1.,"gamma"=>i.gamma,"semantics"=>"full_continuous_budgeted_box")
result["cost_interval"]=[p.lower,p.upper];result["reward_interval"]=[-p.upper,-p.lower]
result["common_posthoc_limit_seconds"]=60.;result["elapsed_seconds"]=cn_now()-deadline.started
result["process_wall_seconds"]=cn_now()-CN_POSTHOC_PROCESS_STARTED;result["master_block_capacity_applicable"]=false
result["native_optimize_events"]=a.events;result["pattern_records"]=p.records
result["input_sha256"]=bytes2hex(sha256(read(ARGS[1])));result["decision_sha256"]=bytes2hex(sha256(read(ARGS[2])))
cn_atomic(ARGS[3],result)
println(JSON.json(Dict("instance_id"=>i.id,"status"=>result["status"],"output"=>ARGS[3])))
