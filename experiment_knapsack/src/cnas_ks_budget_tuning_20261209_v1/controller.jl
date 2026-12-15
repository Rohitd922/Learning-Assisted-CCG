# Native JuMP callbacks into the ONE versioned pure-Python correction controller.
# No Python optimizer or neural runtime is imported in this process.
using PyCall
include("original_adapter.jl")

function cn_bridge_module()
    sys=pyimport("sys");repo=normpath(joinpath(CN_KS_ROOT,".."))
    repo in PyVector(sys."path") || pushfirst!(PyVector(sys."path"),repo)
    util=pyimport("importlib.util");path=joinpath(@__DIR__,"native_bridge.py")
    spec=util.spec_from_file_location("cnas_ks_native_bridge_v6",path)
    mod=util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
end
function cn_controller(a::CNAdapter,mandatory)
    cn_check(a.config);i=a.instance;c=a.config;d=cn_dimensions(i,c);num=cn_numerics(i,c)
    desc=Dict("fingerprint"=>i.fingerprint,"precision"=>cn_hash((c.feasibility_tol,c.integrality_tol,num)),
        "base_rows"=>d.base_rows,"block_rows"=>d.block_rows,"base_variables"=>d.base_variables,
        "block_variables"=>d.block_variables,"row_budget"=>d.row_budget,"variable_budget"=>d.variable_budget,
        "K"=>c.K,"lower_target"=>c.lower_target,"epsilon_pool"=>cn_epsilon(c),"tau_num"=>num.mu)
    callbacks=Dict{String,Any}(
        "clock"=>()->a.deadline.clock(),
        "master_budget"=>()->cn_master_budget_state(a),
        "begin_master_invocation"=>()->cn_begin_master_invocation!(a),
        "rank"=>(x,ids)->begin cn_require(a.deadline,"ranking");a.ranker(Int.(x),String.(ids)) end,
        "validate"=>x->begin b=cn_binary(x,c.integrality_tol);b.valid || error("invalid decision");b.values end,
        "refinement"=>r->(a.refinement=Int(r);nothing),
        "global"=>bound->a.global_check(Float64(bound)),
        "solve"=>(ids,L,guard)->cn_master(a,String.(ids),Float64(L),(r,v,k)->guard(r,v,k)),
        "evaluate"=>(x,id,r)->cn_recourse(a,Int.(x),a.archive[String(id)];refinement=Int(r)),
        "cover"=>(records,mandatory,candidates,remaining)->cn_cover(a,convert(Vector{Any},records),String.(mandatory),String.(candidates),Float64(remaining)))
    bridge=cn_bridge_module()
    controller=pycall(bridge.create,PyObject,desc,callbacks,String.(mandatory))
    return (controller=controller,bridge=bridge)
end
function cn_episode(handle,a,version,ranking_x;incoming=Dict{String,Float64}(),initial_active=nothing)
    result=pycall(handle.bridge.episode,PyAny,handle.controller,sort!(collect(keys(a.archive))),version,
        Int.(ranking_x),a.deadline.ends-a.reserve_seconds,incoming,initial_active)
    return result
end
