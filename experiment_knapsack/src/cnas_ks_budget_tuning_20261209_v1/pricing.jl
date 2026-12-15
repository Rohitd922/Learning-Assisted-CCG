# Original KS pattern-generation construction, with directional endpoints,
# purpose-aware stopping, exact-decision scope, and the common online deadline.
Base.@kwdef mutable struct CNPricingState
    x::Tuple
    fingerprint::String
    patterns::Dict{Any,Any}=Dict{Any,Any}()
    lower::Float64=-Inf
    upper::Float64=Inf
    witness::Any=nothing
    calls::Int=0
    records::Vector{Any}=Any[]
    robust_feasible::Bool=false
    upper_provenance::String="validated_original_pattern_solver_bound"
end
const CN_ORIGINAL_PRICING_PATH=joinpath(CN_KS_ROOT,"src","selective_exact_pricing_aro_v22.jl")
const CN_ORIGINAL_PRICING_CUT=let
    ex=cn_find_original_function(Meta.parseall(read(CN_ORIGINAL_PRICING_PATH,String)),"v22_add_pricing_cut!")
    ex===nothing&&error("Original pricing pattern builder missing")
    ex=deepcopy(ex);ex.args[1].args[1]=:cn_original_add_pricing_cut!;ex
end
Core.eval(@__MODULE__,CN_ORIGINAL_PRICING_CUT)
cn_pricing_width(lo,hi)=isfinite(lo)&&isfinite(hi) ? hi-lo : Inf
function cn_pricing_support(p,z,mu)
    p.lower<=p.upper || error("invariant_violation: pricing interval ordering")
    p.upper<=z+cn_delta(z) && return "no_violation"
    p.lower>z+cn_delta(z)+mu && p.witness!==nothing && return "witness"
    return "unresolved"
end
function cn_global(lower,pricing_states;invariant=false)
    eligible=[p for p in values(pricing_states) if isfinite(p.upper)&&p.robust_feasible]
    isempty(eligible) && return Dict{String,Any}("met"=>false,"upper"=>Inf,"lower"=>lower)
    p=eligible[argmin([q.upper for q in eligible])]
    isfinite(lower)&&p.upper<lower && error("invariant_violation: full-domain upper below retained lower")
    gap=isfinite(lower) ? p.upper-lower : Inf
    normalized=gap/max(1.0,abs(p.upper),abs(lower))
    return Dict{String,Any}("met"=>!invariant&&isfinite(gap)&&normalized<=CN_GLOBAL_NORMALIZED_ACCURACY,
        "upper"=>p.upper,"lower"=>lower,"absolute_gap"=>gap,"normalized_gap"=>normalized,
        "x"=>collect(p.x),"decision_id"=>cn_hash((p.fingerprint,p.x)),
        "robust_feasible"=>true,
        "provenance"=>p.upper_provenance,"registered_normalized_target"=>CN_GLOBAL_NORMALIZED_ACCURACY,
        "attained"=>Dict(string(t)=>isfinite(gap)&&normalized<=t for t in (.001,.005,.01,.02)))
end
function cn_price_result(p,i,z,mu,purpose,reason)
    Dict{String,Any}("status"=>reason,"lower"=>p.lower,"upper"=>p.upper,"width"=>cn_pricing_width(p.lower,p.upper),
        "x"=>collect(p.x),"decision_id"=>cn_hash((i.fingerprint,p.x)),"witness"=>deepcopy(p.witness),"pattern_count"=>length(p.patterns),
        "purpose"=>purpose,"pricing_calls"=>p.calls,"support"=>isfinite(z) ? cn_pricing_support(p,z,mu) : "not_requested",
        "upper_provenance"=>p.upper_provenance,"robust_feasible"=>p.robust_feasible,
        "original_pricing_source_sha256"=>bytes2hex(sha256(read(CN_ORIGINAL_PRICING_PATH))))
end
function cn_price!(a::CNAdapter,p::CNPricingState,z; purpose="separation",warm=nothing,
                   lower_bound=-Inf, on_update=()->false)
    i=a.instance;c=a.config;num=cn_numerics(i,c)
    p.fingerprint==i.fingerprint || error("invariant_violation: pricing model scope changed")
    x=collect(p.x);cn_binary(x,c.integrality_tol).valid || error("invalid pricing decision")
    cn_require(a.deadline,"pricing construction");p.calls+=1
    zero=zeros(Int,i.n);zero_check=cn_witness(i,x,zeros(i.n),zero,zero)
    p.robust_feasible=zero_check.feasible
    p.robust_feasible||error("invariant_violation: pricing fixed x lacks robust zero recourse feasibility")
    # Analytically maximize the valid constant zero-action pattern; this bound
    # needs no optimizer and never enters the pool lower-bound ledger.
    if zero_check.upper<p.upper
        p.upper=zero_check.upper;p.upper_provenance="analytically_maximized_verified_original_zero_recourse_pattern"
    end
    on_update()&&return cn_price_result(p,i,z,num.mu,purpose,"valid_full_domain_gap")
    if purpose=="separation"&&isfinite(z)&&cn_pricing_support(p,z,num.mu)=="no_violation"
        return cn_price_result(p,i,z,num.mu,purpose,"no_violation")
    end
    if isempty(p.patterns)
        # Preserve the original warm/zero initial uncertainty and original
        # recourse-generated first pattern. A missing solver incumbent still
        # has the independently checked original zero action as fallback.
        initial=warm===nothing ? zeros(i.n) : cn_uncertainty(i,warm;repair=true).coordinates
        endpoint=cn_recourse(a,x,initial;role="pricing_initial_recourse")
        y=Int.(endpoint["metadata"]["y"]);r=Int.(endpoint["metadata"]["r"])
        p.patterns[(Tuple(y),Tuple(r))]=(y,r)
        if endpoint["lower"]>p.lower
            p.lower=endpoint["lower"];p.witness=Dict("scenario"=>initial,"scenario_id"=>cn_uncertainty(i,initial).id,"endpoint"=>deepcopy(endpoint))
        end
        push!(p.records,Dict("iteration"=>0,"source"=>"original_initial_warm_or_zero_recourse","scenario"=>initial,
            "endpoint"=>deepcopy(endpoint),"pattern_y"=>y,"pattern_r"=>r))
        p.lower<=p.upper||error("invariant_violation: initial pricing interval contradiction")
    end
    model=Model(optimizer_with_attributes(()->Gurobi.Optimizer(a.env)))
    set_optimizer_attribute(model,"OutputFlag",0)
    @variable(model,0<=xi[1:i.n]<=1)
    @variable(model,eta)
    @constraint(model,sum(xi)<=i.gamma)
    @objective(model,Max,eta)
    first=sum((i.f[j]-i.p_bar[j])*x[j] for j in 1:i.n)
    function add_pattern(y,r)
        # A pattern is feasible independently of xi for the KS formulation.
        check=cn_witness(i,x,zeros(i.n),y,r);check.feasible || error("invariant_violation: infeasible pricing pattern")
        cn_original_add_pricing_cut!(model,eta,xi,x,y,r,i.n,i.f,i.p_bar,i.p_hat)
    end
    for (y,r) in values(p.patterns);add_pattern(y,r);end
    if warm!==nothing
        checked=cn_uncertainty(i,warm;repair=true)
        for j in 1:i.n;set_start_value(xi[j],checked.coordinates[j]);end
    end
    reason="pricing_unresolved"
    for iteration in 1:10000 # Pattern guard, never an outer-round cap.
        cn_remaining(a.deadline)>0 || (reason="budget";break)
        support=isfinite(z) ? cn_pricing_support(p,z,num.mu) : "unresolved"
        width=cn_pricing_width(p.lower,p.upper)
        ordinary=isfinite(p.lower)&&isfinite(p.upper)&&width<=max(0.001,1e-8*max(1.0,abs(p.lower),abs(p.upper)))
        if on_update();reason="valid_full_domain_gap";break;end
        if purpose=="separation"&&support!="unresolved";reason=support;break;end
        if purpose!="separation"&&ordinary;reason="pricing_interval_target";break;end
        ev=cn_optimize!(a,model,"pricing_master";seconds=cn_remaining(a.deadline),extra=Dict{String,Any}(
            "exact_x"=>x,"pattern_count"=>length(p.patterns),"pricing_iteration"=>iteration,"purpose"=>purpose))
        status=termination_status(model);raw=try Float64(objective_bound(model)) catch;Inf end
        ev["raw_solver_upper_bound"]=raw
        if cn_bound_valid(status)&&isfinite(raw)
            if raw+num.bound_pad<p.upper
                p.upper=raw+num.bound_pad;p.upper_provenance="original_validated_recourse_pattern_pricing_solver_upper_bound"
            end
            p.lower<=p.upper || error("invariant_violation: inverted pricing interval")
        end
        ev["retained_full_domain_upper"]=p.upper
        a.event_sink(Dict("kind"=>"pricing_bound","record"=>deepcopy(ev)))
        if on_update();reason="valid_full_domain_gap";break;end
        isfinite(z)&&purpose=="separation"&&cn_pricing_support(p,z,num.mu)=="no_violation" && (reason="no_violation";break)
        if !(has_values(model)&&primal_status(model)==MOI.FEASIBLE_POINT)
            reason=cn_remaining(a.deadline)<=0 ? "budget" : "pricing_unresolved";break
        end
        raw_u=Float64.(value.(xi));checked=cn_uncertainty(i,raw_u;repair=true);u=checked.coordinates
        residuals=Dict("raw_box_lower"=>maximum(max.(-raw_u,0.0);init=0.0),
            "raw_box_upper"=>maximum(max.(raw_u.-1,0.0);init=0.0),"raw_budget"=>Float64(sum(BigFloat.(raw_u))-BigFloat(i.gamma)),
            "repaired_budget"=>Float64(sum(BigFloat.(u))-BigFloat(i.gamma)),"repair_max"=>checked.repair_max)
        cn_remaining(a.deadline)>0 || (reason="budget";break)
        endpoint=cn_recourse(a,x,u;role="pricing_recourse")
        endpoint["lower"]<=endpoint["upper"] || error("invariant_violation: pricing recourse ordering")
        if endpoint["lower"]>p.lower
            p.lower=endpoint["lower"];p.witness=Dict("scenario"=>u,"scenario_id"=>checked.id,"endpoint"=>deepcopy(endpoint))
        end
        p.lower<=p.upper || error("invariant_violation: pricing endpoint contradiction")
        y=Int.(endpoint["metadata"]["y"]);r=Int.(endpoint["metadata"]["r"])
        pattern=(Tuple(y),Tuple(r));new_pattern=!haskey(p.patterns,pattern)
        push!(p.records,Dict("iteration"=>iteration,"lower"=>p.lower,"upper"=>p.upper,
            "scenario_id"=>checked.id,"raw_scenario"=>raw_u,"residuals"=>residuals,"repair_max"=>checked.repair_max,
            "endpoint"=>deepcopy(endpoint),"new_pattern"=>new_pattern))
        if new_pattern;p.patterns[pattern]=(y,r);add_pattern(y,r);end
        if on_update();reason="valid_full_domain_gap";break;end
        support=isfinite(z) ? cn_pricing_support(p,z,num.mu) : "unresolved"
        purpose=="separation"&&support!="unresolved" && (reason=support;break)
        if purpose!="separation"&&isfinite(p.lower)&&isfinite(p.upper)&&p.upper-p.lower<=max(.001,1e-8*max(1.0,abs(p.lower),abs(p.upper)))
            reason="pricing_interval_target";break
        end
        if !new_pattern
            # Do not repeat an identical unresolved precision call indefinitely.
            endpoint=cn_recourse(a,x,u;refinement=1,role="pricing_recourse_refinement")
            if endpoint["lower"]>p.lower
                p.lower=endpoint["lower"];p.witness=Dict("scenario"=>u,"scenario_id"=>checked.id,"endpoint"=>deepcopy(endpoint))
            end
            p.lower<=p.upper || error("invariant_violation: refined pricing endpoint contradiction")
            support=isfinite(z) ? cn_pricing_support(p,z,num.mu) : "unresolved"
            reason=purpose=="separation"&&support!="unresolved" ? support : cn_remaining(a.deadline)<=0 ? "budget" : "pricing_unresolved"
            break
        end
    end
    return cn_price_result(p,i,z,num.mu,purpose,reason)
end
