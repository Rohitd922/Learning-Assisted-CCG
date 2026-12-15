# DATA-ONLY G0 helper. No optimizer or neural runtime is imported.
# Loads literal original CSV parsing/filtering/order and original warm5 sampling.
using JSON, Random, CSV, SHA
const ORIGINAL_DRIVER=normpath(joinpath(@__DIR__,"..","aro","gap_reduction_v5","mlaccCCGlang_terminal_audit_for_bnp.jl"))
function original_definition(name)
    function find(ex)
        if ex isa Expr&&ex.head==:function
            s=ex.args[1];while s isa Expr&&s.head in (:where,:(::));s=s.args[1];end
            s isa Expr&&s.head==:call&&s.args[1]==Symbol(name)&&return ex
        elseif ex isa Expr
            for child in ex.args;r=find(child);r!==nothing&&return r;end
        end
        nothing
    end
    result=find(Meta.parseall(read(ORIGINAL_DRIVER,String)));result===nothing&&error("missing original CSV helper")
    Core.eval(@__MODULE__,result)
end
for name in ("category_to_consistent_folder","parse_uncertainty_vector","load_consistent_warm_start_uncertainties");original_definition(name);end
function main(args)
    length(args)==2||error("Usage: initial_seeds.jl input_plan.json output_seed_receipt.json")
    ispath(args[2])&&error("Immutable seed receipt exists")
    plan=JSON.parsefile(args[1]);rows=Any[]
    for item in plan
        pool,selected=load_consistent_warm_start_uncertainties(String(item["consistent_root"]),Int(item["size"]),Symbol(item["category"]),Float64(item["gamma"]))
        Random.seed!(1);indices=randperm(length(pool))[1:min(5,length(pool))]
        push!(rows,Dict("instance_id"=>item["instance_id"],"pool_size"=>length(pool),"selected_run"=>selected,
            "original_seed"=>1,"selected_indices"=>indices,"initial_scenarios"=>pool[indices],
            "source_sha256"=>bytes2hex(sha256(read(ORIGINAL_DRIVER))),"data_only"=>true))
    end
    open(args[2],"w") do io;JSON.print(io,rows,2);end
end
if abspath(PROGRAM_FILE)==(@__FILE__)
    main(ARGS)
end
