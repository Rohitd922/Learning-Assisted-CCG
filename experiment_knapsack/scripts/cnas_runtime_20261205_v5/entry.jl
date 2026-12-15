# Runtime v5 CLI. One immutable capsule, one shared monotonic online deadline.
# Shared Julia/NN runtime loading is measured separately from instance input/setup.
include(joinpath(@__DIR__,"..","..","src","cnas_runtime_20261205_v5","clock.jl"))
const CN_PROCESS_STARTED_NS=cn_qpc_ns()
const CN_PROCESS_STARTED=CN_PROCESS_STARTED_NS/1e9
using JSON, Dates, SHA, Random
const CN_REPO_ROOT=normpath(joinpath(@__DIR__,"..","..",".."))
include(joinpath(CN_REPO_ROOT,"experiment_knapsack","src","cnas_runtime_20261205_v5","outer.jl"))

function cn_cli(args)
    result=Dict{String,String}();i=1
    while i<=length(args)
        startswith(args[i],"--")&&i<length(args)||error("Expected --key value pairs")
        key=args[i][3:end];haskey(result,key)&&error("duplicate argument "*key);result[key]=args[i+1];i+=2
    end
    allowed=Set(["input","output","K","lower-target","stage","protocol","size","python","model-root","protocol-sha256","test-allow-small-size"])
    isempty(setdiff(Set(keys(result)),allowed))||error("Unknown CLI setting; no hidden iteration/deadline overrides")
    all(haskey(result,k) for k in ("input","output","K","lower-target","stage","size","python","model-root","protocol-sha256"))||error("Missing frozen CLI settings")
    return result
end
function cn_validate_minmax_protocol(options,L,U)
    (L,U) in ((4,8),(8,16),(16,32))||error("Unregistered MIN/MAX band")
    stage=options["stage"]
    stage in ("correctness","establishment","calibration","primary")||error("Unknown MIN/MAX stage")
    if !haskey(options,"protocol")
        stage=="correctness"||error("A frozen MIN/MAX protocol is required")
        return Dict("stage"=>stage,"lower_target"=>L,"hard_ceiling"=>U,
            "minmax_rule_path"=>nothing,"minmax_rule_sha256"=>nothing,"source_validation"=>"ungated_correctness_only")
    end
    protocol_path=abspath(options["protocol"])
    bytes2hex(sha256(read(protocol_path)))==options["protocol-sha256"]||error("Frozen protocol checksum differs")
    protocol=JSON.parsefile(protocol_path)
    get(protocol,"stage",nothing)==stage||error("Frozen protocol stage differs")
    get(protocol,"online_seconds",nothing)==600||error("Frozen online budget differs")
    haskey(protocol,"outer_max_iterations")&&protocol["outer_max_iterations"]===nothing||error("Hidden outer iteration limit")
    get(protocol,"correctness_gate_passed",false)===true||error("Numerical correctness gate is not passed")
    occursin(r"^[0-9a-fA-F]{64}$",string(get(protocol,"plan_sha256","")))||error("Explicit immutable plan checksum required")
    bands=get(protocol,"band_candidates",nothing)
    bands==[[4,8],[8,16],[16,32]]||error("Frozen MIN/MAX candidate bands differ")
    if stage=="primary"
        get(protocol,"selected_band",nothing)==[L,U]||error("Selected operating band differs")
        if get(protocol,"application_calibration_passed",false)!==true
            get(protocol,"performance_gate_override_authorized",false)===true &&
                get(protocol,"missed_gate_disclosed",false)===true || error("MIN/MAX calibration has not passed and missed-gate authority is absent")
            authority_relative=get(protocol,"user_authorization_path",nothing)
            expected_authority=joinpath(CN_REPO_ROOT,"experiments","cnas_runtime_20261205_v5","analysis","user_authorization_v1.json")
            authority_relative isa String && abspath(joinpath(CN_REPO_ROOT,authority_relative))==abspath(expected_authority) || error("Exact recorded user authorization required")
            authority_sha=bytes2hex(sha256(read(expected_authority)))
            get(protocol,"user_authorization_sha256",nothing)==authority_sha || error("User authorization checksum differs")
            get(get(protocol,"evidence_sha256",Dict()),replace(relpath(expected_authority,CN_REPO_ROOT),'\\'=>'/'),nothing)==authority_sha || error("User authority not frozen as evidence")
            authority=JSON.parsefile(expected_authority)
            get(authority,"performance_gate_reply",nothing)=="Complete all 754; disclose any missed calibration gate" &&
                get(authority,"complete_all_754_despite_performance_gate_failure",false)===true &&
                get(authority,"correctness_override_authorized",true)===false || error("User authorization scope differs")
            !isempty(get(protocol,"missed_calibration_requirements",[])) || error("Actual missed calibration requirements must be disclosed")
        end
    end
    rule_relative=get(protocol,"minmax_rule_path",nothing)
    rule_relative isa String||error("MIN/MAX rule path missing")
    rule_path=abspath(joinpath(CN_REPO_ROOT,rule_relative));rule_local=relpath(rule_path,CN_REPO_ROOT)
    (isabspath(rule_local)||first(splitpath(rule_local))=="..")&&error("MIN/MAX rule outside workspace")
    rule_sha=get(protocol,"minmax_rule_sha256",nothing)
    bytes2hex(sha256(read(rule_path)))==rule_sha||error("MIN/MAX scientific rule checksum differs")
    rule=JSON.parsefile(rule_path)
    get(rule,"candidate_bands",nothing)==[[4,8],[8,16],[16,32]]||error("MIN/MAX scientific rule candidate bands differ")
    frozen=get(protocol,"source_sha256",nothing)
    frozen isa AbstractDict&&!isempty(frozen)||error("Frozen source table missing")
    normalized=Dict(replace(String(path),'\\'=>'/')=>String(expected) for (path,expected) in frozen)
    length(normalized)==length(frozen)||error("Duplicate normalized source identities")
    required=vcat([joinpath(@__DIR__,"entry.jl")],filter(isfile,readdir(joinpath(CN_REPO_ROOT,"experiment_knapsack","src","cnas_runtime_20261205_v5");join=true)),
        [joinpath(CN_REPO_ROOT,"experiments","cnas_runtime_20261205_v5","controller.py"),
         joinpath(CN_REPO_ROOT,"experiments","cnas_runtime_20261205_v5","__init__.py"),
         joinpath(CN_REPO_ROOT,"experiments","cnas_repaired_20261205_v3","contract.py"),
         joinpath(CN_REPO_ROOT,"experiments","cnas_repaired_20261205_v3","timing.py")])
    for path in required
        relative=replace(relpath(path,CN_REPO_ROOT),'\\'=>'/')
        get(normalized,relative,nothing)==bytes2hex(sha256(read(path)))||error("Active MIN/MAX dependency not source-bound: "*relative)
    end
    for (relative,expected) in normalized
        path=abspath(joinpath(CN_REPO_ROOT,relative));local_relative=relpath(path,CN_REPO_ROOT)
        (isabspath(local_relative)||first(splitpath(local_relative))=="..")&&error("Source outside workspace")
        bytes2hex(sha256(read(path)))==expected||error("Frozen source changed: "*relative)
    end
    return Dict("stage"=>stage,"lower_target"=>L,"hard_ceiling"=>U,
        "minmax_rule_path"=>rule_relative,"minmax_rule_sha256"=>rule_sha,"source_validation"=>"all_active_and_frozen_sources_checked")
end
function cn_json_safe(v)
    if v isa AbstractFloat;return isfinite(v) ? v : nothing
    elseif v isa NamedTuple;return Dict(String(k)=>cn_json_safe(x) for (k,x) in pairs(v))
    elseif v isa AbstractDict;return Dict(string(k)=>cn_json_safe(x) for (k,x) in v)
    elseif v isa Tuple||v isa AbstractArray;return [cn_json_safe(x) for x in v]
    else;return v;end
end
function cn_atomic(path,payload)
    isfile(path)&&error("Immutable output already exists: "*path)
    mkpath(dirname(path));temp=path*".partial."*string(getpid())
    open(temp,"w") do io;JSON.print(io,cn_json_safe(payload),2);end
    for retry in 1:40
        try
            mv(temp,path;force=false)
            return
        catch err
            (err isa Base.IOError||err isa SystemError)&&retry<40||rethrow()
            sleep(min(.005retry,.05))
        end
    end
end
function cn_start_neural(options)
    script=joinpath(CN_REPO_ROOT,"experiment_knapsack","src","cnas_runtime_20261205_v5","neural_worker.py")
    cmd=Cmd([options["python"],"-u",script,options["model-root"]])
    # Do not persist ambient environment or credentials. Only numerical thread
    # controls are explicitly added to the inherited child environment.
    io=open(addenv(cmd,"OMP_NUM_THREADS"=>"1","MKL_NUM_THREADS"=>"1","OPENBLAS_NUM_THREADS"=>"1"),"r+")
    ready=JSON.parse(readline(io));ready["ready"]||error("Original neural worker unavailable")
    write(io,JSON.json(Dict("op"=>"load","size"=>parse(Int,options["size"])))*"\n");flush(io)
    loaded=JSON.parse(readline(io));loaded["ok"]||error(loaded["error"])
    return io,Dict("worker_ready"=>ready,"size_model_load"=>loaded)
end
function cn_entry_exception_status(err,deadline,algorithm_entered)
    if err isa InterruptException
        return !algorithm_entered&&deadline!==nothing&&cn_remaining(deadline)<=0 ? "budget" : "interrupted"
    end
    return "error"
end
function cn_setup_budget_result(deadline;instance_id=nothing,archive=Dict(),native_events=Any[],initial_records=Any[])
    cn_remaining(deadline)<=0||error("Setup budget may be declared only after actual monotonic deadline expiry")
    Dict{String,Any}("schema_version"=>2,"application"=>"ks","phase"=>"instance_setup_budget","algorithm_entered"=>false,
        "status"=>"budget","instance_id"=>instance_id,"primary_decision"=>nothing,"last_accepted"=>nothing,
        "accepted_for_current_pool"=>false,"instance_fingerprint"=>nothing,"reference_scale"=>nothing,"epsilon_pool"=>nothing,
        "dimensions"=>nothing,"archive"=>deepcopy(archive),"native_optimize_events"=>deepcopy(native_events),
        "initial_scenario_records"=>deepcopy(initial_records),"outer_rounds"=>Any[],"outer_max_iterations"=>nothing,
        "online_limit_seconds"=>deadline.configured_seconds,"effective_deadline_span_seconds"=>deadline.ends-deadline.started,
        "online_started_ns"=>deadline.started_ns,"online_deadline_ns"=>deadline.deadline_ns,"online_elapsed_seconds"=>deadline.clock()-deadline.started,
        "cooperative_overrun_seconds"=>max(0.,deadline.clock()-deadline.ends))
end
function cn_entry(options)
    output=abspath(options["output"]);ispath(output)&&error("Output capsule exists; never resume/restart silently")
    K=parse(Int,options["K"]);K in (8,16,32)||error("Unregistered calibration capacity")
    L=parse(Int,options["lower-target"])
    protocol_validation_started=cn_now()
    minmax_proof=cn_validate_minmax_protocol(options,L,K)
    protocol_validation_seconds=cn_now()-protocol_validation_started
    size=parse(Int,options["size"])
    size in (20,30,40,50,60,70,80)||get(options,"test-allow-small-size","false")=="true"||error("Unsupported frozen model size")
    mkpath(output)
    shared_started=cn_now();worker=nothing;model_metadata=nothing;deadline=nothing;algorithm_entered=false;online_clock=nothing
    try
        worker,model_metadata=cn_start_neural(options)
        shared_seconds=cn_now()-shared_started
        started_utc=string(now(UTC));deadline=CNDeadline(600.0)
        python_sys=pyimport("sys")
        CN_REPO_ROOT in PyVector(python_sys."path")||pushfirst!(PyVector(python_sys."path"),CN_REPO_ROOT)
        timing=pyimport("experiments.cnas_repaired_20261205_v3.timing")
        clock_proof=pycall(timing.qpc_snapshot,PyAny)
        clock_proof["shared_epoch_verified"]===true||error("Native/Python QPC epoch mismatch")
        online_clock=pycall(timing.OnlineClock,PyObject,joinpath(output,"online_clock.json"),600.;started_ns=deadline.started_ns)
        # The ONE online clock is already running before any per-instance read,
        # scale selection, uncertainty repair, Gurobi environment or master.
        raw=JSON.parsefile(options["input"]);data=raw["data"]
        get(raw,"launch_allowed",true)==false&&error("Input is a nonlaunchable gated proposal")
        get(raw,"distribution_status","")=="pending_protocol_approval"&&error("Input distribution is pending protocol approval")
        i=CNInstance(raw["instance_id"],data);i.n==size||error("instance/model size mismatch")
        reference=Float64(get(raw,"reference_scale",cn_fallback_scale(i)))
        scale_source=String(get(raw,"scale_source","conservative_total_coefficient_upper_absolute_sum"))
        config=CNConfig(K=K,lower_target=L,reference_scale=reference,scale_source=scale_source);cn_check(config)
        rawpool=get(raw,"initial_scenarios",nothing)
        if rawpool===nothing
            warm=get(raw,"warm_start_uncertainties",nothing);warm===nothing&&error("No original initial/warm pool; fallback prohibited")
            isempty(warm)&&error("Empty original warm pool")
            Random.seed!(1);indices=randperm(length(warm))[1:min(5,length(warm))];rawpool=warm[indices]
        end
        cn_require(deadline,"original optimizer environment")
        env=Gurobi.Env();neural=CNNeural(io=worker,instance=i,deadline=deadline,raw_instance=data)
        native_event_index=Ref(0)
        a=CNAdapter(instance=i,config=config,deadline=deadline,env=env,ranker=(x,ids)->cn_rank(neural,x,ids,a.archive),
            event_sink=record->begin
                native_event_index[]+=1
                cn_atomic(joinpath(output,"native_events",lpad(string(native_event_index[]),7,'0')*".json"),record)
            end)
        order=String[]
        initial_records=Any[]
        for point in rawpool
            id,fresh,record=cn_admit!(a,order,Float64.(point);source="original_initial_seed")
            record["raw_coordinates"]=Float64.(point);push!(initial_records,record)
        end
        isempty(order)&&error("No valid initial scenario")
        handle=cn_controller(a,[first(order)])
        receipt=Dict{String,Any}("schema_version"=>2,"application"=>"ks","instance_id"=>i.id,"size"=>i.n,
            "protocol_sha256"=>options["protocol-sha256"],"started_utc"=>started_utc,"online_seconds"=>600,
            "implementation_source_version"=>"cnas_runtime_20261205_v5","clock_epoch_proof"=>clock_proof,
            "lower_target"=>L,"block_cap"=>K,"minmax_band"=>[L,K],"minmax_protocol"=>minmax_proof,
            "minmax_rule_path"=>minmax_proof["minmax_rule_path"],"minmax_rule_sha256"=>minmax_proof["minmax_rule_sha256"],
            "online_started_ns"=>deadline.started_ns,"online_deadline_ns"=>deadline.deadline_ns,
            "outer_max_iterations"=>nothing,"input_sha256"=>bytes2hex(sha256(read(options["input"]))),
            "initial_scenario_ids"=>order,"initial_required_core"=>Dict(first(order)=>"original required initial block"),
            "initial_scenario_records"=>initial_records,
            "model_metadata"=>model_metadata,"shared_model_load_seconds"=>shared_seconds,
            "shared_protocol_validation_seconds"=>protocol_validation_seconds,
            "owned_neural_worker_pid"=>getpid(worker),
            "source_sha256"=>Dict(basename(path)=>bytes2hex(sha256(read(path))) for path in vcat(
                [joinpath(@__DIR__,"entry.jl")],filter(isfile,readdir(joinpath(CN_REPO_ROOT,"experiment_knapsack","src","cnas_runtime_20261205_v5");join=true)))))
        receipt["shared_controller_sha256"]=bytes2hex(sha256(read(joinpath(CN_REPO_ROOT,"experiments","cnas_runtime_20261205_v5","controller.py"))))
        receipt["original_master_builder_sha256"]=bytes2hex(sha256(read(joinpath(CN_KS_ROOT,"src","persistent_active_exact_master_aro_v22.jl"))))
        receipt["original_recourse_source_sha256"]=bytes2hex(sha256(read(CN_ORIGINAL_RECOURSE_PATH)))
        receipt["original_recourse_construction_ast_sha256"]=CN_ORIGINAL_RECOURSE_PREFIX_SHA256
        receipt["original_V7_search_sha256"]=bytes2hex(sha256(read(CN_V7_AP)))
        receipt["original_V5_search_primitives_sha256"]=bytes2hex(sha256(read(CN_V5_AP)))
        cn_atomic(joinpath(output,"started.json"),receipt)
        a.timings["initialization_inclusive"]=cn_now()-deadline.started
        event_index=Ref(0)
        algorithm_entered=true
        result=cn_run!(a,handle,order;neural=neural,on_record=record->begin
            event_index[]+=1;cn_atomic(joinpath(output,"events",lpad(string(event_index[]),6,'0')*".json"),record)
        end)
        result["minmax_rule_path"]=minmax_proof["minmax_rule_path"];result["minmax_rule_sha256"]=minmax_proof["minmax_rule_sha256"]
        algorithm_seconds=cn_now()-deadline.started
        serialization_started=cn_now();cn_atomic(joinpath(output,"result.json"),result)
        serialization=cn_now()-serialization_started
        complete=merge(receipt,Dict("finished_utc"=>string(now(UTC)),"execution_status"=>"completed","algorithm_status"=>result["status"],
            "timing"=>Dict("process_wall_seconds"=>cn_now()-CN_PROCESS_STARTED,"model_load_seconds"=>shared_seconds,
                "algorithm_wall_seconds"=>algorithm_seconds,"serialization_seconds"=>serialization,
                "online_including_serialization_seconds"=>cn_now()-deadline.started,
                "cooperative_overrun_including_serialization_seconds"=>max(0.0,cn_now()-deadline.ends)),
            "result_path"=>joinpath(output,"result.json"),"result_sha256"=>bytes2hex(sha256(read(joinpath(output,"result.json")))),"error"=>nothing))
        cn_atomic(joinpath(output,"complete.json"),complete)
        online_clock.finish()
        println(JSON.json(Dict("instance_id"=>i.id,"status"=>result["status"],"accepted_outer_rounds"=>result["accepted_outer_rounds"],"output"=>output)))
    catch err
        classification=cn_entry_exception_status(err,deadline,algorithm_entered)
        if classification=="budget"
            setup=cn_setup_budget_result(deadline;instance_id=(@isdefined raw) ? get(raw,"instance_id",nothing) : nothing,
                archive=(@isdefined a) ? a.archive : Dict(),native_events=(@isdefined a) ? a.events : Any[],
                initial_records=(@isdefined initial_records) ? initial_records : Any[])
            setup["lower_target"]=L;setup["block_cap"]=K;setup["minmax_band"]=[L,K];setup["minmax_protocol"]=minmax_proof
            setup["minmax_rule_path"]=minmax_proof["minmax_rule_path"];setup["minmax_rule_sha256"]=minmax_proof["minmax_rule_sha256"]
            serialization_started=cn_now();cn_atomic(joinpath(output,"result.json"),setup)
            complete=Dict("schema_version"=>2,"application"=>"ks","execution_status"=>"completed","algorithm_status"=>"budget",
                "phase"=>"instance_setup_budget","algorithm_entered"=>false,"protocol_sha256"=>options["protocol-sha256"],
                "lower_target"=>L,"block_cap"=>K,"minmax_band"=>[L,K],"minmax_protocol"=>minmax_proof,
                "minmax_rule_path"=>minmax_proof["minmax_rule_path"],"minmax_rule_sha256"=>minmax_proof["minmax_rule_sha256"],
                "input_sha256"=>nothing,"finished_utc"=>string(now(UTC)),"result_sha256"=>bytes2hex(sha256(read(joinpath(output,"result.json")))),
                "timing"=>Dict("model_load_seconds"=>(@isdefined shared_seconds) ? shared_seconds : nothing,
                    "algorithm_wall_seconds"=>cn_now()-deadline.started,"serialization_seconds"=>cn_now()-serialization_started,
                    "online_including_serialization_seconds"=>cn_now()-deadline.started,"process_wall_seconds"=>cn_now()-CN_PROCESS_STARTED),"error"=>nothing)
            cn_atomic(joinpath(output,"complete.json"),complete)
            online_clock!==nothing&&online_clock.finish()
            return setup
        end
        failure=Dict("schema_version"=>2,"application"=>"ks","execution_status"=>classification,"error"=>sprint(showerror,err),
            "lower_target"=>L,"block_cap"=>K,"minmax_band"=>[L,K],"minmax_protocol"=>minmax_proof,
            "finished_utc"=>string(now(UTC)),"protocol_sha256"=>options["protocol-sha256"],"process_wall_seconds"=>cn_now()-CN_PROCESS_STARTED)
        isfile(joinpath(output,"error.json"))||cn_atomic(joinpath(output,"error.json"),failure)
        rethrow()
    finally
        if worker!==nothing
            try;write(worker,JSON.json(Dict("op"=>"close"))*"\n");flush(worker);close(worker);catch;end
        end
    end
end
if abspath(PROGRAM_FILE)==(@__FILE__);cn_entry(cn_cli(ARGS));end
