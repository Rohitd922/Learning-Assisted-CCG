# Versioned KS numerical adapter. Historical sources and results are read-only.
# The optimization expressions below are the original V22 builder and the
# original solve_fixed_first_stage formulation, with structured endpoint output.
using JuMP, Gurobi, SHA
import MathOptInterface as MOI
include("policy.jl")

const CN_KS_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
if !isdefined(@__MODULE__, :v22_new_persistent_master_state)
    include(joinpath(CN_KS_ROOT,"src","persistent_active_exact_master_aro_v22.jl"))
end
include("clock.jl")
cn_hash(v) = bytes2hex(sha256(repr(v)))

# Import the ACTUAL original recourse construction rather than maintaining a
# parallel formulation. Only its solve/status/output tail is replaced by the
# structured interval wrapper below. The original file remains untouched.
const CN_ORIGINAL_RECOURSE_PATH=joinpath(CN_KS_ROOT,"src","ro_functions.jl")
function cn_find_original_function(expression,name)
    if expression isa Expr&&expression.head==:function
        signature=expression.args[1]
        while signature isa Expr&&signature.head in (:where,:(::));signature=signature.args[1];end
        signature isa Expr&&signature.head==:call&&signature.args[1]==Symbol(name)&&return expression
    elseif expression isa Expr
        for child in expression.args
            found=cn_find_original_function(child,name);found!==nothing&&return found
        end
    end
    return nothing
end
function cn_original_recourse_expression()
    original=cn_find_original_function(Meta.parseall(read(CN_ORIGINAL_RECOURSE_PATH,String)),"solve_fixed_first_stage")
    original===nothing&&error("Original fixed recourse function not found")
    signature=original.args[1]
    positional=[arg for arg in signature.args[2:end] if !(arg isa Expr&&arg.head==:parameters)]
    body=original.args[2].args
    endpoint=findfirst(ex->ex isa Expr&&ex.head==:macrocall&&string(ex.args[1])=="@objective",body)
    endpoint===nothing&&error("Original recourse objective anchor changed")
    prefix=deepcopy(body[1:endpoint])
    construction=Expr(:function,Expr(:call,:cn_original_recourse_builder,positional...),
        Expr(:block,prefix...,:(return model,y,r)))
    return construction
end
const CN_ORIGINAL_RECOURSE_CONSTRUCTION=cn_original_recourse_expression()
const CN_ORIGINAL_RECOURSE_PREFIX_SHA256=cn_hash(Base.remove_linenums!(deepcopy(CN_ORIGINAL_RECOURSE_CONSTRUCTION)))
Core.eval(@__MODULE__,CN_ORIGINAL_RECOURSE_CONSTRUCTION)

struct CNDeadline
    started::Float64
    ends::Float64
    clock::Function
    configured_seconds::Float64
    started_ns::Union{Nothing,Int64}
    deadline_ns::Union{Nothing,Int64}
end
function CNDeadline(seconds::Real=600.0;clock=cn_now)
    seconds>=0&&isfinite(seconds)||error("Invalid configured deadline")
    if clock===cn_now
        started_ns=cn_qpc_ns();deadline_ns=started_ns+round(Int64,seconds*1e9)
        return CNDeadline(started_ns/1e9,deadline_ns/1e9,clock,Float64(seconds),started_ns,deadline_ns)
    end
    started=clock()
    return CNDeadline(started,started+seconds,clock,Float64(seconds),nothing,nothing)
end
CNDeadline(started::Real,ends::Real,clock::Function)=CNDeadline(Float64(started),Float64(ends),clock,Float64(ends-started),nothing,nothing)
cn_remaining(d::CNDeadline)=d.deadline_ns===nothing ? max(0.0,d.ends-d.clock()) : max(0.0,(d.deadline_ns-cn_qpc_ns())/1e9)
function cn_require(d::CNDeadline, phase)
    cn_remaining(d)>0 || throw(InterruptException())
end

Base.@kwdef struct CNConfig
    K::Int
    lower_target::Int=5
    budget_arm::String="A"
    total_master_budget::Int=8
    inner_master_budget::Int=3
    routine_admission_limit::Int=3
    reference_scale::Float64
    scale_source::String
    feasibility_tol::Float64=1e-9
    integrality_tol::Float64=1e-9
    master_seconds::Float64=30.0
    recourse_seconds::Float64=30.0
    relative_gap::Float64=0.0125
    threads::Int=1
end
cn_epsilon(c)=CN_POOL_RELATIVE_ACCURACY*c.reference_scale
cn_delta(z)=max(1e-8,1e-8*max(1.0,abs(z)))
function cn_check(c::CNConfig)
    b=cn_budget_policy(c.budget_arm)
    c.total_master_budget==b["total_master_budget"]&&c.inner_master_budget==b["inner_master_budget"]&&c.routine_admission_limit==b["routine_admission_limit"]||error("Per-instance A/B/C budget config differs")
    c.K==16 && isfinite(c.reference_scale) && c.reference_scale>=1 || error("invalid fixed capacity/scale")
    c.lower_target==5 || error("Registered MIN5/MAX16 operating band differs")
    c.threads==1 && c.master_seconds==30 && c.recourse_seconds==30 && c.relative_gap==0.0125 || error("frozen solver contract changed")
    c.feasibility_tol==1e-9 && c.integrality_tol==1e-9 || error("original physical tolerance changed")
end

struct CNInstance
    id::String
    n::Int
    f::Vector{Float64}
    p_bar::Vector{Float64}
    t::Vector{Float64}
    p_hat::Vector{Float64}
    C::Float64
    w::Vector{Float64}
    gamma::Float64
    fingerprint::String
end
function CNInstance(id,data)
    n=length(data["f"])
    vectors=[Float64.(data[k]) for k in ("f","p_bar","t","p_hat","w")]
    all(length(v)==n && all(isfinite,v) for v in vectors) || error("invalid original coefficients")
    C=Float64(data["C"]); gamma=Float64(data["budget_uncertainity_parameter"])
    isfinite(C) && C>=0 && 0<=gamma<=n || error("KS zero recourse feasibility or uncertainty contract fails")
    return CNInstance(String(id),n,vectors[1],vectors[2],vectors[3],vectors[4],C,vectors[5],gamma,
        cn_hash((id,vectors,C,gamma,"KS_MIN_TOTAL_V22")))
end
cn_fallback_scale(i::CNInstance)=max(1.0,sum(abs.(i.f.-i.p_bar))+sum(max.(abs.(i.f),abs.(i.p_hat.-i.f)))+sum(abs.(i.p_hat)))
function cn_numerics(i,c)
    x_l1=sum(abs.(i.f.-i.p_bar))
    r_l1=sum(max.(abs.(i.f),abs.(i.p_hat.-i.f)))+sum(abs.(i.p_hat))
    round_pad=16eps(Float64)*(1+x_l1+r_l1)
    mu=c.feasibility_tol+c.integrality_tol*(x_l1+r_l1)+round_pad
    return (mu=mu,bound_pad=mu,round_pad=round_pad,recourse_pad=c.feasibility_tol+c.integrality_tol*r_l1+round_pad,
        assumption="conditional_on_solver_valid_bounds_and_declared_feasibility_integrality_contract; padding_not_verified_exact_arithmetic_bound")
end

# All original variable-in-set constraints are explicit and accounted for:
# X: binary+lower+upper =3n; each y/r: binary+lower+upper=6n.
cn_dimensions(i,c)=(base_rows=3i.n,block_rows=8i.n+2,base_variables=i.n+1,
    block_variables=2i.n,row_budget=3i.n+1+c.K*(8i.n+2),variable_budget=i.n+1+2i.n*c.K)
function cn_model_dimensions(model)
    types=Dict{String,Int}(); total=0
    for (F,S) in list_of_constraint_types(model)
        allowed=(F==VariableRef && S in (MOI.ZeroOne,MOI.LessThan{Float64},MOI.GreaterThan{Float64})) ||
            (F==AffExpr && S in (MOI.LessThan{Float64},MOI.GreaterThan{Float64}))
        allowed || error("invariant_violation: unknown original explicit constraint type $(F), $(S)")
        count=num_constraints(model,F,S); types[string(F," in ",S)]=count; total+=count
    end
    return (rows=total,variables=num_variables(model),types=types)
end
cn_bound_valid(status)=string(status) in ("OPTIMAL","TIME_LIMIT","ITERATION_LIMIT","NODE_LIMIT","SOLUTION_LIMIT","INTERRUPTED","OTHER_LIMIT")
cn_master_quality_adequate(status,gap)=string(status)=="OPTIMAL" || (isfinite(gap)&&gap<=CN_MASTER_RELATIVE_GAP)
cn_master_eligible(valid,status,gap)=valid&&cn_bound_valid(status)&&cn_master_quality_adequate(status,gap)
function cn_binary(values,tol)
    # Python dataclass decisions arrive as tuples, while recourse certificates
    # carry lists. Canonicalize both transports to the same binary vector.
    raw=Float64.(collect(values))
    finite=all(isfinite,raw)
    snapped=finite ? round.(Int,raw) : Int[]
    residual=finite ? maximum(abs.(raw.-snapped);init=0.0) : Inf
    valid=finite && all(v->v in (0,1),snapped) && residual<=tol
    return (valid=valid,values=snapped,raw=raw,residual=residual)
end
# With binary witnesses, 256-bit summation exactly represents the sums/products
# of these Float64 model coefficients for the supported n<=80. Outward conversion
# bounds host evaluation; it does not turn Gurobi bounds into exact certificates.
function cn_down(v::BigFloat)
    f=Float64(v); return BigFloat(f)>v ? prevfloat(f) : f
end
function cn_up(v::BigFloat)
    f=Float64(v); return BigFloat(f)<v ? nextfloat(f) : f
end
function cn_witness(i,x,u,y,r)
    return setprecision(BigFloat,256) do
        linking=maximum([max(y[j]-x[j],r[j]-y[j],0) for j in 1:i.n];init=0)
        capacity=sum(BigFloat(i.w[j])*y[j]+BigFloat(i.t[j])*r[j] for j in 1:i.n)-BigFloat(i.C)
        coefficients_y=i.p_hat.*u.-i.f; coefficients_r=.-i.p_hat.*u
        cost=sum(BigFloat((i.f.-i.p_bar)[j])*x[j]+BigFloat(coefficients_y[j])*y[j]+BigFloat(coefficients_r[j])*r[j] for j in 1:i.n)
        (feasible=linking<=0 && capacity<=0,linking=Float64(linking),capacity=cn_up(capacity),
            lower=cn_down(cost),upper=cn_up(cost))
    end
end
function cn_exact_budget_excess(i,u)
    # At most80 Float64 coordinates in[0,1] span exponents down to-1074.
    # 2048binary bits therefore represent every sum here exactly, including
    # subnormals; this checks the original domain without a new tolerance.
    setprecision(BigFloat,2048) do
        sum(BigFloat.(u))>BigFloat(i.gamma)
    end
end
function cn_uncertainty(i,point; repair=false)
    raw=Float64.(point); length(raw)==i.n && all(isfinite,raw) || error("invalid uncertainty coordinates")
    u=copy(raw)
    if repair
        u=clamp.(u,0.0,1.0)
        cn_exact_budget_excess(i,u) && sum(u)>i.gamma && (u .*= i.gamma/sum(u))
        # Inward correction for floating summation of the original budget.
        while cn_exact_budget_excess(i,u)
            j=argmax(u); u[j]=prevfloat(u[j])
        end
    end
    all(v->0<=v<=1,u) && !cn_exact_budget_excess(i,u) || error("uncertainty membership unresolved")
    return (coordinates=u,id=cn_hash((i.fingerprint,Tuple(u))),repair_max=maximum(abs.(u.-raw);init=0.0))
end

Base.@kwdef mutable struct CNAdapter
    instance::CNInstance
    config::CNConfig
    deadline::CNDeadline
    env::Any
    archive::Dict{String,Vector{Float64}}=Dict{String,Vector{Float64}}()
    ranker::Function
    events::Vector{Dict{String,Any}}=Dict{String,Any}[]
    refinement::Int=0
    model_version::Int=0
    recourse_cache::Dict{Any,Any}=Dict{Any,Any}()
    last_x::Any=nothing
    master_cache::Any=nothing
    actual_master_calls::Int=0
    invocation_master_calls::Int=0
    master_invocation_id::Int=0
    master_budget_invocations::Vector{Dict{String,Any}}=Dict{String,Any}[]
    global_check::Function=bound->Dict("met"=>false)
    reserve_seconds::Float64=0.0
    timings::Dict{String,Float64}=Dict{String,Float64}()
    event_sink::Function=event->nothing
end
include("master_budget.jl")

function cn_timed(a,phase,operation)
    started=a.deadline.clock()
    try
        operation()
    finally
        a.timings[phase]=get(a.timings,phase,0.0)+a.deadline.clock()-started
    end
end
function cn_optimize!(a,model,role; seconds, extra=Dict{String,Any}(), component_deadline=Inf)
    cn_require(a.deadline,role)
    role=="master"&&cn_require_master_capacity(a)
    set_optimizer_attribute(model,"Threads",1)
    set_optimizer_attribute(model,"FeasibilityTol",a.config.feasibility_tol)
    set_optimizer_attribute(model,"IntFeasTol",a.config.integrality_tol)
    protected=role in ("pricing_master","pricing_recourse","pricing_recourse_refinement") ? 0.0 : a.reserve_seconds
    limit=min(seconds,cn_remaining(a.deadline)-protected,component_deadline-a.deadline.clock()); limit>0 || throw(InterruptException())
    set_optimizer_attribute(model,"TimeLimit",limit)
    event=Dict{String,Any}("phase"=>role,"started_monotonic"=>a.deadline.clock(),"time_limit"=>limit,
        "remaining_at_start"=>cn_remaining(a.deadline),"threads"=>1,"completed"=>false)
    merge!(event,extra);role=="master"&&(event["application_master_optimize_started"]=false);push!(a.events,event)
    if !haskey(event,"dimensions")
        event["dimensions"]=Dict("rows"=>num_constraints(model;count_variable_in_set_constraints=true),"variables"=>num_variables(model),
            "constraint_types"=>Dict(string(F," in ",S)=>num_constraints(model,F,S) for (F,S) in list_of_constraint_types(model)))
    end
    a.event_sink(Dict("kind"=>"optimize_begin","record"=>deepcopy(event)))
    solver_started=a.deadline.clock()
    try
        # Logging/construction consume the same budget. Refresh immediately
        # before optimize, also preserving the selector's local2s endpoint.
        actual_limit=min(seconds,cn_remaining(a.deadline)-protected,component_deadline-a.deadline.clock())
        actual_limit>0||throw(InterruptException())
        set_optimizer_attribute(model,"TimeLimit",actual_limit)
        event["actual_time_limit"]=actual_limit
        cn_remaining(a.deadline)>protected&&a.deadline.clock()<component_deadline||throw(InterruptException())
        role=="master"&&cn_commit_master_optimize!(a,event)
        optimize!(model)
        event["solver_status"]=string(termination_status(model)); event["completed"]=true
    finally
        if role=="master"&&!get(event,"application_master_optimize_started",false)
            event["phase"]="master_allocation_denied";event["requested_phase"]="master"
            event["allocation_denied_reason"]="pre_optimize_guard_or_deadline";event["actual_optimizer_calls"]=0
            event["master_budget_state"]=cn_master_budget_state(a)
        end
        event["elapsed_seconds"]=a.deadline.clock()-event["started_monotonic"]
        event["solver_optimize_seconds"]=a.deadline.clock()-solver_started
        event["remaining_after"]=cn_remaining(a.deadline)
        event["cooperative_overrun_seconds"]=max(0.0,a.deadline.clock()-a.deadline.ends)
        a.timings["solver_"*role]=get(a.timings,"solver_"*role,0.0)+event["solver_optimize_seconds"]
        a.event_sink(Dict("kind"=>"optimize_end","record"=>deepcopy(event)))
    end
    return event
end

include("persistent_master.jl")

function cn_master(a::CNAdapter,ids,L,guard)
    cn_require(a.deadline,"master construction");cn_require_master_capacity(a); i=a.instance;c=a.config;num=cn_numerics(i,c);dim=cn_dimensions(i,c)
    length(ids)<=c.K && !isempty(ids) || error("invariant_violation: block cap/nonempty")
    started=a.deadline.clock()
    state,local_ids,persistent_transition=cn_persistent_transition(a,ids,L)
    a.model_version+=1
    d=cn_model_dimensions(state.model)
    d.rows==dim.base_rows+length(ids)*dim.block_rows+Int(isfinite(L)) && d.variables==dim.base_variables+length(ids)*dim.block_variables || error("invariant_violation: original dimensions changed")
    d.rows+Int(!isfinite(L))<=dim.row_budget && d.variables<=dim.variable_budget || error("invariant_violation: native row/variable cap")
    # Match the paper's declared relative master target. The archive-level
    # primal audit remains mandatory; pool epsilon is a recorded diagnostic.
    absolute_target=CN_MASTER_ABSOLUTE_GAP
    set_optimizer_attribute(state.model,"MIPGap",CN_MASTER_RELATIVE_GAP)
    set_optimizer_attribute(state.model,"MIPGapAbs",absolute_target)
    rebuild=a.deadline.clock()-started
    guard(d.rows,d.variables,["base","scenario","bound"])
    ev=cn_optimize!(a,state.model,"master";seconds=c.master_seconds,extra=Dict{String,Any}(
        "active"=>collect(ids),"installed_bound"=>L,"dimensions"=>Dict("rows"=>d.rows,"variables"=>d.variables,"constraint_types"=>d.types),
        "row_budget"=>dim.row_budget,"variable_budget"=>dim.variable_budget,"block_cap"=>c.K,"model_version"=>a.model_version,
        "refinement"=>a.refinement,"rebuild_seconds"=>rebuild,"persistent_master"=>deepcopy(persistent_transition),
        "configured_relative_gap"=>CN_MASTER_RELATIVE_GAP,"configured_absolute_gap"=>absolute_target,
        "automatic_zero_gap_tail"=>false))
    model=state.model;status=termination_status(model);raw=try Float64(objective_bound(model)) catch;-Inf end
    meta=Dict{String,Any}("persistent_master"=>deepcopy(persistent_transition),"rebuild_seconds"=>rebuild,"raw_solver_bound"=>raw,"objective_separation_margin"=>num.mu,
        "model_version"=>a.model_version,"model_fingerprint"=>cn_hash((i.fingerprint,ids,L,a.model_version)),"installed_bound"=>L,
        "constraint_types"=>d.types,"numerical_contract"=>num.assumption,"residuals"=>Dict{String,Any}(),"bound_status_valid"=>cn_bound_valid(status))
    bound=cn_bound_valid(status)&&isfinite(raw) ? raw-num.bound_pad : nothing
    x=Int[];z=NaN;valid=false
    if has_values(model) && primal_status(model)==MOI.FEASIBLE_POINT
        bx=cn_binary(value.(state.X),c.integrality_tol);meta["residuals"]["x_integrality"]=bx.residual
        meta["raw_x"]=bx.raw;z=Float64(objective_value(model));valid=bx.valid && isfinite(z)
        block_residuals=Dict{String,Any}()
        for id in ids
            k=local_ids[id];by=cn_binary(value.(state.y[k]),c.integrality_tol);br=cn_binary(value.(state.r[k]),c.integrality_tol)
            record=Dict{String,Any}("y_integrality"=>by.residual,"r_integrality"=>br.residual,"raw_y"=>by.raw,"raw_r"=>br.raw)
            if bx.valid&&by.valid&&br.valid
                witness=cn_witness(i,bx.values,a.archive[id],by.values,br.values)
                record["linking"]=witness.linking;record["capacity"]=witness.capacity;record["epigraph"]=witness.upper-z
                valid &= witness.feasible && witness.upper<=z+num.mu
            else; valid=false;end
            block_residuals[id]=record
        end
        meta["residuals"]["blocks"]=block_residuals
        floor_residual=isfinite(L) ? L-z : 0.0;meta["residuals"]["bound_row"]=floor_residual
        valid &= floor_residual<=num.mu
        # Check raw bound ordering only against independently validated primal.
        valid && bound!==nothing && bound>z+num.mu && error("invariant_violation: lower bound above original primal")
        # A canonical binary decision remains available for an independently
        # constructed full-pool primal even when the raw solver y/r is invalid.
        bx.valid && (x=bx.values)
        valid && (a.last_x=copy(x))
    end
    # A valid optimization bound is scoped to the original model independently
    # of whether its incumbent supplies an independently checked primal action.
    meta["actual_objective"]=isfinite(z) ? z : nothing
    meta["configured_relative_gap"]=CN_MASTER_RELATIVE_GAP;meta["configured_absolute_gap"]=absolute_target
    meta["master_accuracy_refinement"]=a.refinement;meta["automatic_zero_gap_tail"]=false
    meta["native_target_sufficiency"]=isfinite(z) ? cn_native_target_sufficiency(z,num.mu,cn_epsilon(c);raw_bound=raw,bound_status_valid=cn_bound_valid(status)) : nothing
    meta["canonical_x_validated"]=!isempty(x)
    meta["validated_primal"]=valid
    gap=try Float64(relative_gap(model)) catch;Inf end
    # An eligible original native incumbent plus the complete archive level
    # audit may be handed off with an explicitly uncertified pool gap. Only
    # independently attained full-domain bounds can claim global convergence.
    eligible=cn_master_eligible(valid,status,gap)
    meta["master_comparison_quality_adequate"]=cn_master_quality_adequate(status,gap)
    meta["required_native_master_relative_gap"]=CN_MASTER_RELATIVE_GAP
    meta["actual_relative_gap"]=gap;meta["actual_absolute_gap"]=valid&&bound!==nothing ? z-bound : nothing
    ev["result_metadata"]=deepcopy(meta)
    a.event_sink(Dict("kind"=>"master_validation","record"=>deepcopy(ev)))
    return Dict("x"=>x,"z"=>isfinite(z) ? z : NaN,"solver_bound"=>bound,"delta"=>isfinite(z) ? cn_delta(z) : 1e-8,
        "eligible"=>eligible,"status"=>string(status),"metadata"=>meta)
end

function cn_recourse(a::CNAdapter,x,u; refinement=0, role="recourse")
    cn_require(a.deadline,"recourse construction");i=a.instance;c=a.config;num=cn_numerics(i,c)
    bx=cn_binary(x,c.integrality_tol);bx.valid || error("invalid fixed binary decision")
    checked=cn_uncertainty(i,u);x=bx.values;u=checked.coordinates
    key=(i.fingerprint,Tuple(x),Tuple(u),c.feasibility_tol,c.integrality_tol,refinement,"original_fixed_recourse_v2")
    haskey(a.recourse_cache,key) && return deepcopy(a.recourse_cache[key])
    model,y,r=cn_original_recourse_builder(a.env,x,u,i.n,i.f,i.p_bar,i.t,i.p_hat,i.C,i.w)
    set_optimizer_attribute(model,"MIPGap",0.0);set_optimizer_attribute(model,"MIPGapAbs",0.0)
    refinement>0 && set_optimizer_attribute(model,"NumericFocus",3)
    ev=cn_optimize!(a,model,role;seconds=c.recourse_seconds,extra=Dict{String,Any}("exact_x"=>x,"exact_scenario_id"=>checked.id,"refinement"=>refinement))
    status=termination_status(model);raw=try Float64(objective_bound(model)) catch;-Inf end
    lo=cn_bound_valid(status)&&isfinite(raw) ? raw-num.recourse_pad : -Inf
    zero=zeros(Int,i.n);best=cn_witness(i,x,u,zero,zero);best.feasible || error("invariant_violation: zero recourse infeasible")
    best_y=zero;best_r=zero;residuals=Dict{String,Any}("fallback_zero_feasible"=>true,"x_integrality"=>bx.residual)
    if has_values(model) && primal_status(model)==MOI.FEASIBLE_POINT
        by=cn_binary(value.(y),c.integrality_tol);br=cn_binary(value.(r),c.integrality_tol)
        residuals["y_integrality"]=by.residual;residuals["r_integrality"]=br.residual
        residuals["raw_y"]=by.raw;residuals["raw_r"]=br.raw
        if by.valid&&br.valid
            witness=cn_witness(i,x,u,by.values,br.values)
            residuals["linking"]=witness.linking;residuals["capacity"]=witness.capacity
            if witness.feasible && witness.upper<best.upper;best=witness;best_y=by.values;best_r=br.values;end
        end
    end
    hi=best.upper
    lo<=hi || error("invariant_violation: recourse bound/primal ordering")
    metadata=Dict{String,Any}("raw_solver_bound"=>raw,"raw_solver_primal"=>has_values(model) ? Float64(objective_value(model)) : nothing,
        "solver_status"=>string(status),"residuals"=>residuals,"y"=>best_y,"r"=>best_r,"units"=>"original_TOTAL_cost",
        "numerical_contract"=>num.assumption,"bound_padding"=>num.recourse_pad,"exact_scenario"=>u,"exact_x"=>x,
        "original_recourse_source_sha256"=>bytes2hex(sha256(read(CN_ORIGINAL_RECOURSE_PATH))),
        "original_recourse_construction_ast_sha256"=>CN_ORIGINAL_RECOURSE_PREFIX_SHA256,
        "scenario_id"=>checked.id,"actual_absolute_gap"=>isfinite(lo) ? hi-lo : nothing)
    result=Dict{String,Any}("lower"=>lo,"upper"=>hi,"feasible"=>true,"provenance"=>"original_KS_fixed_recourse_formulation",
        "precision"=>refinement==0 ? "baseline_zero_gap" : "NumericFocus3_zero_gap","metadata"=>metadata)
    ev["endpoint"]=deepcopy(result);a.recourse_cache[key]=deepcopy(result)
    a.event_sink(Dict("kind"=>"recourse_endpoint","record"=>deepcopy(ev)))
    return result
end

function cn_cover(a,records,mandatory,candidates,remaining)
    i=a.instance;c=a.config;dim=cn_dimensions(i,c);cn_require(a.deadline,"selector construction")
    local_deadline=a.deadline.clock()+min(2.0,remaining,cn_remaining(a.deadline))
    ids=sort!(collect(Set(vcat(String.(candidates),String.(mandatory)))))
    model=Model(optimizer_with_attributes(()->Gurobi.Optimizer(a.env)));set_optimizer_attribute(model,"OutputFlag",0)
    @variable(model,q[ids],Bin)
    for id in mandatory;@constraint(model,q[String(id)]==1);end
    for rec in records
        get(rec,"excluded_by_bound",false) && continue
        edges=String.(rec["violators"]);isempty(edges) && return Dict("status"=>"infeasible","selected"=>String[],"optimal"=>true,"metadata"=>Dict("reason"=>"empty known witness edge"))
        @constraint(model,sum(q[id] for id in edges)>=1)
    end
    @constraint(model,sum(q[id] for id in ids)>=1)
    @constraint(model,sum(q[id] for id in ids)<=c.K)
    @constraint(model,dim.base_rows+1+sum(dim.block_rows*q[id] for id in ids)<=dim.row_budget)
    @constraint(model,dim.base_variables+sum(dim.block_variables*q[id] for id in ids)<=dim.variable_budget)
    @objective(model,Min,sum(dim.block_rows*q[id] for id in ids))
    set_optimizer_attribute(model,"Seed",20261205);set_optimizer_attribute(model,"MIPGap",0.0)
    left=min(local_deadline-a.deadline.clock(),cn_remaining(a.deadline));left>0 || return Dict("status"=>"timeout","selected"=>String[],"optimal"=>false,"metadata"=>Dict())
    try
        cn_optimize!(a,model,"selector";seconds=left,component_deadline=local_deadline)
    catch err
        if err isa InterruptException&&cn_remaining(a.deadline)>0
            return Dict("status"=>"timeout","selected"=>String[],"optimal"=>false,"metadata"=>Dict("selector_deadline_before_optimize"=>true))
        end
        rethrow()
    end
    status=termination_status(model)
    chosen=has_values(model)&&primal_status(model)==MOI.FEASIBLE_POINT ? [id for id in ids if value(q[id])>0.5] : String[]
    raw_q=has_values(model) ? Dict(id=>Float64(value(q[id])) for id in ids) : Dict{String,Float64}()
    integer_residual=isempty(raw_q) ? nothing : maximum(abs(v-round(v)) for v in values(raw_q))
    missing_core=setdiff(String.(mandatory),chosen)
    uncovered=count(!get(rec,"excluded_by_bound",false)&&isempty(intersect(chosen,String.(rec["violators"]))) for rec in records)
    valid=!isempty(chosen)&&length(chosen)<=c.K&&all(id in chosen for id in mandatory)&&
        all(get(rec,"excluded_by_bound",false)||!isempty(intersect(chosen,String.(rec["violators"]))) for rec in records)
    return Dict("status"=>valid ? (status==MOI.OPTIMAL ? "optimal" : "feasible") : status==MOI.INFEASIBLE ? "infeasible" : "timeout",
        "selected"=>chosen,"optimal"=>valid&&status==MOI.OPTIMAL&&integer_residual!==nothing&&integer_residual<=c.integrality_tol,
        "metadata"=>Dict("solver_status"=>string(status),"independently_verified"=>valid,"raw_q"=>raw_q,
            "integrality_residual"=>integer_residual,"missing_core"=>missing_core,"uncovered_obligations"=>uncovered,
            "selected_count"=>length(chosen),"selected_rows_with_bound_reserve"=>dim.base_rows+1+length(chosen)*dim.block_rows,
            "selected_variables"=>dim.base_variables+length(chosen)*dim.block_variables))
end
