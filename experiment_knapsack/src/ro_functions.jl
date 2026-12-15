using JuMP
using Gurobi
using DataStructures
using PyCall

####################################################################################################################################
################################# solve master problem for a fixed first stage decision ############################################
"""
    solve_fixed_first_stage(model_env, first_stage_decision
    , uncertainty, instance_size, f, p_bar, t, p_hat, C, w)

Solve the optimization problem with fixed x first stage decision values and given uncertainty.

# Arguments
- `model_env::Gurobi.Env`: The Gurobi environment.
- `first_stage_decision::Vector{Bool}`: Fixed vector of x first stage decision values.
- `uncertainty::Vector{Float64}`: Vector of uncertainties.
- `instance_size::Int`: Number of items.
- `f::Vector{Float64}`: vector of fixed cost of items.
- `p_bar::Vector{Float64}`: Vector of p_bar expected profit values.
- `t::Vector{Float64}`: Vector of t capacity reduction values.
- `p_hat::Vector{Float64}`: Vector of p_hat profit degradation values.
- `C::Float64`: Capacity constraint.
- `w::Vector{Float64}`: Vector of weights of each product.

# Returns
- `Float64`: The objective value of the optimization problem.
"""
function solve_fixed_first_stage(
    model_env,
    first_stage_decision,
    uncertainty,
    instance_size,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w;
    solve_time_limit_sec::Float64 = -1.0,
    mip_relative_gap::Float64 = -1.0,
    mip_focus::Int = -1,
    incumbent_stall_time_sec::Float64 = -1.0,
    global_deadline_sec::Float64 = Inf,
    return_diagnostics::Bool = false,
    feasibility_tolerance::Float64 = -1.0,
    integrality_tolerance::Float64 = -1.0,
)

    model = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(model_env), "OutputFlag" => 0))

    @variable(model, r[1:instance_size], Bin)
    @variable(model, y[1:instance_size], Bin)

    @constraint(model, sum(w[j]*y[j] + t[j]*r[j] for j in 1:instance_size) <= C)
    @constraint(model, [j=1:instance_size], y[j] <= first_stage_decision[j])
    @constraint(model, [j=1:instance_size], r[j] <= y[j])

    obj_component_1 = sum((f[j]-p_bar[j]) * first_stage_decision[j] for j in 1:instance_size)
    obj_component_2 = sum((p_hat[j] * uncertainty[j] - f[j]) * y[j] - p_hat[j] * uncertainty[j] * r[j] for j in 1:instance_size)

    @objective(model, Min, obj_component_1 + obj_component_2)

    feasibility_tolerance > 0 && set_optimizer_attribute(model, "FeasibilityTol", feasibility_tolerance)
    integrality_tolerance > 0 && set_optimizer_attribute(model, "IntFeasTol", integrality_tolerance)

    if solve_time_limit_sec > 0.0
        prepare_gurobi_mip_solve!(
            model;
            role = "fixed_first_stage_ap_evaluation",
            time_limit_sec = solve_time_limit_sec,
            relative_gap = mip_relative_gap,
            mip_focus = mip_focus,
            incumbent_stall_time_sec = incumbent_stall_time_sec,
        )
    end
    if solve_time_limit_sec > 0.0
        optimize_with_incumbent_stall_recovery!(
            model;
            global_deadline_sec = global_deadline_sec,
        )
    else
        optimize!(model)
    end
    solve_diagnostics = require_usable_mip_solution(model, "fixed_first_stage_ap_evaluation")
    objective = objective_value(model)
    comparison_gap_limit = mip_relative_gap >= 0.0 ? mip_relative_gap : 0.0
    comparison_adequate =
        comparison_quality_adequate(solve_diagnostics, comparison_gap_limit)

    if return_diagnostics
        return OrderedDict(
            "objective_value" => objective,
            # Optional original-recourse witnesses for conservative archive
            # audits. Exposing them does not change the model or solve policy.
            "primal_y" => Float64.(value.(y)),
            "primal_r" => Float64.(value.(r)),
            "termination_status" => solve_diagnostics.termination_status,
            "primal_status" => solve_diagnostics.primal_status,
            "feasible_incumbent" => solve_diagnostics.feasible_incumbent,
            "terminated_for_incumbent_stall" =>
                solve_diagnostics.terminated_for_incumbent_stall,
            "incumbent_stall_recovery_attempted" =>
                solve_diagnostics.incumbent_stall_recovery_attempted,
            "incumbent_stall_recovery_completed" =>
                solve_diagnostics.incumbent_stall_recovery_completed,
            "incumbent_stall_recovery_skipped_deadline_exhausted" =>
                solve_diagnostics.incumbent_stall_recovery_skipped_deadline_exhausted,
            "solver_relative_gap" => solve_diagnostics.solver_relative_gap,
            "solver_objective_bound" => solve_diagnostics.solver_objective_bound,
            "comparison_gap_limit" => comparison_gap_limit,
            "comparison_quality_adequate" => comparison_adequate,
        )
    end
    return objective
end

####################################################################################################################################
################################# solve master problem with a set of uncertain demands exactly #####################################



"""
    solve_master_exact(model_exact_env, instance_size, uncertainty_dict, f, p_bar, t, p_hat, C, w)

Solve the master problem with a set of uncertain demands exactly.

# Arguments
- `model_exact_env::Gurobi.Env`: The Gurobi environment.
- `instance_size::Int`: Number of items.
- `uncertainty_dict::Dict{Int, Vector{Float64}}`: Dictionary of uncertainties.
- `f::Vector{Float64}`: Vector of fixed cost of items.
- `p_bar::Vector{Float64}`: Vector of p_bar expected profit values.
- `t::Vector{Float64}`: Vector of t capacity reduction values.
- `p_hat::Vector{Float64}`: Vector of p_hat profit degradation values.
- `C::Float64`: Capacity constraint.
- `w::Vector{Float64}`: Vector of weights of each product.

# Returns
- `OrderedDict{Any, Any}`: The results of the optimization including objective value, decision variables, and selected uncertainty.
"""
function solve_master_exact(
    model_exact_env,
    instance_size,
    uncertainty_dict,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w;
    solve_time_limit_sec::Float64 = -1.0,
    mip_relative_gap::Float64 = -1.0,
    mip_focus::Int = -1,
    incumbent_stall_time_sec::Float64 = -1.0,
    global_deadline_sec::Float64 = Inf,
)

    model_exact = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(model_exact_env)))
    set_optimizer_attribute(model_exact, "OutputFlag", 0)

    #set_optimizer_attribute(model, "TimeLimit", 100)

    @variable(model_exact, X[1:instance_size], Bin, lower_bound=0, upper_bound=1)
    @variable(model_exact, mu)

    num_master_uncertainty = length(uncertainty_dict)

    for i in 1:num_master_uncertainty

        uncertainty = uncertainty_dict[i]

        model_exact[Symbol("r", i)] = @variable(model_exact, [1:instance_size], base_name = string("r",i), lower_bound=0, upper_bound=1, Bin)
        model_exact[Symbol("y", i)] = @variable(model_exact, [1:instance_size], base_name = string("y",i), lower_bound=0, upper_bound=1, Bin)

        obj_component_1 = sum((f[j]-p_bar[j]) * X[j] for j in 1:instance_size)
        obj_component_2 = sum((p_hat[j] * uncertainty[j] - f[j]) * model_exact[Symbol("y",i)][j] - p_hat[j] * uncertainty[j] * model_exact[Symbol("r",i)][j] for j in 1:instance_size)

        model_exact[Symbol("c", i)] = @constraint(model_exact, obj_component_1 + obj_component_2 <= mu)

        @constraint(model_exact, sum(w[j]*model_exact[Symbol("y",i)][j] + t[j]*model_exact[Symbol("r",i)][j] for j in 1:instance_size) <= C)

        @constraint(model_exact, [j=1:instance_size], model_exact[Symbol("y",i)][j] <= X[j])
        @constraint(model_exact, [j=1:instance_size], model_exact[Symbol("r",i)][j] <= model_exact[Symbol("y",i)][j])

        @objective(model_exact, Min, mu)
    end

    if solve_time_limit_sec > 0.0
        prepare_gurobi_mip_solve!(
            model_exact;
            role = "exact_master_objective",
            time_limit_sec = solve_time_limit_sec,
            relative_gap = mip_relative_gap,
            mip_focus = mip_focus,
            incumbent_stall_time_sec = incumbent_stall_time_sec,
        )
    end
    if solve_time_limit_sec > 0.0
        optimize_with_incumbent_stall_recovery!(
            model_exact;
            global_deadline_sec = global_deadline_sec,
        )
    else
        optimize!(model_exact)
    end
    solve_diagnostics = require_usable_mip_solution(model_exact, "exact_master_objective")
    comparison_gap_limit = mip_relative_gap >= 0.0 ? mip_relative_gap : 0.0
    comparison_adequate =
        comparison_quality_adequate(solve_diagnostics, comparison_gap_limit)

    uncertainty_constraint_slack = Float64[]

    for i in 1:num_master_uncertainty
        uncertainty_constraint_slack = append!(uncertainty_constraint_slack, normalized_rhs(model_exact[Symbol("c", i)])-JuMP.value(model_exact[Symbol("c", i)]))
    end
        
    results = OrderedDict{Any, Any}()
    results["objective_value"] = objective_value(model_exact)
    results["first_stage_decision"] = value.(model_exact[:X])
    #results["uncertainty_set"] = uncertainty_dict
    results["uncertainty_constraint_slack"] = uncertainty_constraint_slack
    results["termination_status"] = solve_diagnostics.termination_status
    results["primal_status"] = solve_diagnostics.primal_status
    results["feasible_incumbent"] = solve_diagnostics.feasible_incumbent
    results["terminated_for_incumbent_stall"] =
        solve_diagnostics.terminated_for_incumbent_stall
    results["incumbent_stall_recovery_attempted"] =
        solve_diagnostics.incumbent_stall_recovery_attempted
    results["incumbent_stall_recovery_completed"] =
        solve_diagnostics.incumbent_stall_recovery_completed
    results["incumbent_stall_recovery_skipped_deadline_exhausted"] =
        solve_diagnostics.incumbent_stall_recovery_skipped_deadline_exhausted
    results["solver_relative_gap"] = solve_diagnostics.solver_relative_gap
    results["solver_objective_bound"] = solve_diagnostics.solver_objective_bound
    results["comparison_gap_limit"] = comparison_gap_limit
    results["comparison_quality_adequate"] = comparison_adequate

    selected_uncertainty_index = argmin(uncertainty_constraint_slack)
    results["selected_uncertainty"] = uncertainty_dict[selected_uncertainty_index]
    return results
end

####################################################################################################################################
################################# solve adversary problem for a fixed first stage decision ###########################################

"""
    solve_adversarial_enumeration_exact(model_env, first_stage_decision, uncertainty_dict, instance_size, f, p_bar, t, p_hat, C, w)

Solve the adversary problem for a fixed first stage decision.

# Arguments
- `model_env::Gurobi.Env`: The Gurobi environment.
- `first_stage_decision::Vector{Bool}`: Fixed vector of first stage decision values.
- `uncertainty_dict::Dict{Int, Vector{Float64}}`: Dictionary of uncertainties.
- `instance_size::Int`: Number of items.
- `f::Vector{Float64}`: Vector of fixed cost of items.
- `p_bar::Vector{Float64}`: Vector of p_bar expected profit values.
- `t::Vector{Float64}`: Vector of t capacity reduction values.
- `p_hat::Vector{Float64}`: Vector of p_hat profit degradation values.
- `C::Float64`: Capacity constraint.
- `w::Vector{Float64}`: Vector of weights of each product.

# Returns
- `OrderedDict{Any, Any}`: The results of the optimization including objective value, selected uncertainty, and all objective values.
"""
function solve_adversarial_enumeration_exact(
    model_env,
    first_stage_decision,
    uncertainty_dict,
    instance_size,
    f,
    p_bar,
    t,
    p_hat,
    C,
    w;
    global_deadline_sec::Float64 = Inf,
    per_solve_time_limit_sec::Float64 = -1.0,
    mip_relative_gap::Float64 = -1.0,
    mip_focus::Int = -1,
    incumbent_stall_time_sec::Float64 = -1.0,
)

    num_uncertainties = length(uncertainty_dict)

    store_objective_values = []
    store_solve_diagnostics = []

    for uncertainty_index in 1:num_uncertainties

        uncertainty = uncertainty_dict[uncertainty_index]

        ss_model = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(model_env)))
        set_optimizer_attribute(ss_model, "OutputFlag", 0)
        #set_optimizer_attribute(model, "TimeLimit", 600)

        @variable(ss_model, y[1:instance_size], Bin, lower_bound=0, upper_bound=1)
        @variable(ss_model, r[1:instance_size], Bin, lower_bound=0, upper_bound=1)

        @constraint(ss_model, sum(w[j]*y[j] + t[j]*r[j] for j in 1:instance_size) <= C)
        @constraint(ss_model, [j=1:instance_size], y[j] <= first_stage_decision[j])
        @constraint(ss_model, [j=1:instance_size], r[j] <= y[j])

        obj_component_1 = sum((f[j]-p_bar[j]) * first_stage_decision[j] for j in 1:instance_size)
        obj_component_2 = sum((p_hat[j] * uncertainty[j] - f[j]) * y[j] - p_hat[j] * uncertainty[j] * r[j] for j in 1:instance_size)

        @objective(ss_model, Min, obj_component_1 + obj_component_2)

        if per_solve_time_limit_sec > 0.0
            solve_limit = isfinite(global_deadline_sec) ?
                remaining_solve_time_limit(global_deadline_sec, per_solve_time_limit_sec) :
                per_solve_time_limit_sec
            prepare_gurobi_mip_solve!(
                ss_model;
                role = "exact_master_subset_verification",
                time_limit_sec = solve_limit,
                relative_gap = mip_relative_gap,
                mip_focus = mip_focus,
                incumbent_stall_time_sec = incumbent_stall_time_sec,
            )
        end
        if per_solve_time_limit_sec > 0.0
            optimize_with_incumbent_stall_recovery!(
                ss_model;
                global_deadline_sec = global_deadline_sec,
            )
        else
            optimize!(ss_model)
        end
        solve_diagnostics =
            require_usable_mip_solution(ss_model, "exact_master_subset_verification")
        #println("Objective value: ", objective_value(model))
        push!(store_objective_values, objective_value(ss_model))
        push!(store_solve_diagnostics, OrderedDict(
            "termination_status" => solve_diagnostics.termination_status,
            "primal_status" => solve_diagnostics.primal_status,
            "terminated_for_incumbent_stall" =>
                solve_diagnostics.terminated_for_incumbent_stall,
            "incumbent_stall_recovery_attempted" =>
                solve_diagnostics.incumbent_stall_recovery_attempted,
            "incumbent_stall_recovery_completed" =>
                solve_diagnostics.incumbent_stall_recovery_completed,
            "incumbent_stall_recovery_skipped_deadline_exhausted" =>
                solve_diagnostics.incumbent_stall_recovery_skipped_deadline_exhausted,
            "solver_relative_gap" => solve_diagnostics.solver_relative_gap,
            "solver_objective_bound" => solve_diagnostics.solver_objective_bound,
        ))
    end

    max_objective_value_index = argmax(store_objective_values)
    second_stage_result = OrderedDict()
    second_stage_result["max_objective_value"] = store_objective_values[max_objective_value_index]
    second_stage_result["selected_uncertainty"] = uncertainty_dict[max_objective_value_index]
    second_stage_result["all_objective_values"] = store_objective_values
    second_stage_result["solve_diagnostics"] = store_solve_diagnostics
    return second_stage_result
end

####################################################################################################################################
########################################### formulate the master phase 1 problem ####################################################


"""
    formulate_master_phase_1(master_phase1_env,uncertainty_set, instance_size, f, p_bar, t, p_hat, C, w)

Formulate the master phase 1 problem.
    master_phase_1 = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(master_phase1_env)))
# Arguments
- `uncertainty_set::Dict{Int, Vector{Float64}}`: Dictionary of uncertainties.
- `instance_size::Int`: Number of items.
- `f::Vector{Float64}`: Vector of fixed cost of items.
- `p_bar::Vector{Float64}`: Vector of p_bar expected profit values.
- `t::Vector{Float64}`: Vector of t capacity reduction values.
- `p_hat::Vector{Float64}`: Vector of p_hat profit degradation values.
- `C::Float64`: Capacity constraint.
- `w::Vector{Float64}`: Vector of weights of each product.

# Returns
- `Model`: The formulated master phase 1 model.
"""
function formulate_master_phase_1(master_phase1_env, uncertainty_set, instance_size, f, p_bar, t, p_hat, C, w)

    num_uncertainties = length(uncertainty_set)

    master_phase_1 = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(master_phase1_env)))
    set_optimizer_attribute(master_phase_1, "OutputFlag", 0)

    master_phase_1[Symbol("X")] = @variable(master_phase_1, [1:instance_size], base_name = "X", lower_bound=0, upper_bound=1, Bin)

    @variable(master_phase_1, r[1:instance_size], Bin)
    @variable(master_phase_1, y[1:instance_size], Bin)

    @variable(master_phase_1, z[1:num_uncertainties], Bin, lower_bound=0, upper_bound=1)
    #### selected uncertainty vector 
    @variable(master_phase_1, ua[1:instance_size])

    @constraint(master_phase_1, sum(z) == 1)
    @constraint(master_phase_1, sum(w[i]*y[i] + t[i]*r[i] for i in 1:instance_size) <= C)
    @constraint(master_phase_1, [i=1:instance_size], y[i] <= master_phase_1[Symbol("X")][i])
    @constraint(master_phase_1, [i=1:instance_size], r[i] <= y[i])

    uncertainty_matrix = hcat(collect(values(sort((uncertainty_set))))...)
    #### Calculate row-wise maximum and minimum
    max_values = mapslices(maximum, uncertainty_matrix, dims=2)
    min_values = mapslices(minimum, uncertainty_matrix, dims=2)
    max_u = vec(max_values)
    min_u = vec(min_values)
    
    @constraint(master_phase_1, min_u .<= ua .<= max_u)
    
    @constraint(master_phase_1, uncertainty_matrix * z .== ua)

    obj_comp_1 = sum((f[i]-p_bar[i]) * master_phase_1[Symbol("X")][i] for i in 1:instance_size)
    obj_comp_2 = sum((p_hat[i] * ua[i] - f[i]) * y[i] - p_hat[i] * ua[i] * r[i] for i in 1:instance_size)
    @objective(master_phase_1, Min, obj_comp_1 + obj_comp_2)

    return master_phase_1
end

####################################################################################################################################
########################################### Accelarated CCG master phase 1 and phase 2 #############################################

"""
    solve_master_accelerated_CCG(master_phase1_env, master_phase2_env, master_uncertainty_dict, instance_size, f, p_bar, t, p_hat, C, w)

Solve the master problem using an accelerated column-and-constraint generation (CCG) approach.

# Arguments
- `master_phase1_env::Gurobi.Env`: The Gurobi environment for phase 1.
- `master_phase2_env::Gurobi.Env`: The Gurobi environment for phase 2.
- `instance_size::Int`: Number of items.
- `f::Vector{Float64}`: Vector of fixed cost of items.
- `p_bar::Vector{Float64}`: Vector of p_bar expected profit values.
- `t::Vector{Float64}`: Vector of t capacity reduction values.
- `p_hat::Vector{Float64}`: Vector of p_hat profit degradation values.
- `C::Float64`: Capacity constraint.
- `w::Vector{Float64}`: Vector of weights of each product.
- `master_uncertainty_dict::Dict{Int, Vector{Float64}}`: Dictionary of uncertainties.

# Returns
- `Vector{OrderedDict{Any, Any}}`: List of results from each iteration including objective values and selected uncertainties.
"""
function solve_master_accelerated_CCG(
                                    master_phase1_env, master_phase2_env, 
                                    master_uncertainty_dict, instance_size, 
                                    f, p_bar, t, p_hat, C, w,
                                    )

    num_master_uncertainty = length(master_uncertainty_dict)

    master_model_phase1 = formulate_master_phase_1(master_phase1_env, master_uncertainty_dict, instance_size, f, p_bar, t, p_hat, C, w)

    master_result_list = []

    for iter_num in 1:num_master_uncertainty

        result_master_dict = OrderedDict()

        optimize!(master_model_phase1)

        index = findall(val -> isapprox(val, 1.0; atol=1E-4), abs.(value.(master_model_phase1[:z])))   ## Find the index of the selected uncertainty
        @assert(length(index) == 1, "TU of z not satisfied => Multiple or no indices selected")
        @assert(isapprox(sum(value.(master_model_phase1[:z])),1, atol=1E-5), "TU of z not satisfied => Sum of z not equal to 1")
        
        for i in 1:length(master_model_phase1[:z])
            @assert(isapprox(value.(master_model_phase1[:z])[i],0,atol=1E-4) || isapprox(value.(master_model_phase1[:z])[i],1,atol=1E-4), "TU of z not satisfied => z not binary")
        end

        decision_phase1 = abs.(value.(master_model_phase1[:X]))
        ua_uncertainty_phase1 = value.(master_model_phase1[:ua])
        z_uncertainty_list = value.(master_model_phase1[:z])

        result_master_dict["iteration"] = iter_num
        result_master_dict["master_decision_phase1"] = decision_phase1
        result_master_dict["selected_uncertainty_phase1"] = ua_uncertainty_phase1
        result_master_dict["z_list_phase1"] = z_uncertainty_list
        result_master_dict["objective_value_phase1"] = objective_value(master_model_phase1)


        ##### the master phase 2 problem is solved using the same enumeration scheme as the adversary problem
        master_solution_phase2 = solve_adversarial_enumeration_exact(master_phase2_env, decision_phase1, master_uncertainty_dict, instance_size, f, p_bar, t, p_hat, C, w)

        result_master_dict["objective_value_master_second_stage"] = master_solution_phase2["max_objective_value"]
        result_master_dict["selected_uncertainty_phase2"] = master_solution_phase2["selected_uncertainty"]
        result_master_dict["all_phase2_objective_values"] = master_solution_phase2["all_objective_values"]

        push!(master_result_list, result_master_dict)

        ua_diff = abs.(result_master_dict["selected_uncertainty_phase1"] - result_master_dict["selected_uncertainty_phase2"])
        ua_diff_sum = sum(ua_diff)
        if isapprox(ua_diff_sum, 0; atol=1e-4)
            # println("The selected uncertainty in the first stage is the same as the selected uncertainty in the second stage")
            break
        end

        @constraint(master_model_phase1, master_model_phase1[:z][index[1]] == 0)
    end
    return master_result_list   ##### in the CCG loop use [end] to get the last dict element of the list
end

####################################################################################################################################
############################################ NN adverarial solves ###############################################################

function forward_pass_adversarial(
                                ml_model,
                                instance,
                                decision,
                                uncertainties,
                                instance_scaler,
                                uncertainty_scaler,
                                output_scaler;
                                batch_size = 1000
                                )

    num_uncertainties = size(uncertainties, 1)
    instance_size = length(decision)

    function scaler_feature_dim(scaler_obj)
        try
            return Int(length(Array(scaler_obj.min_)))
        catch
            return -1
        end
    end

    instance_scaler_dim = scaler_feature_dim(instance_scaler)
    uncertainty_scaler_dim = scaler_feature_dim(uncertainty_scaler)
    use_deepset_inputs = (instance_scaler_dim == 8) && (uncertainty_scaler_dim == 8)

    if use_deepset_inputs
        expected_min_len = 5 * instance_size + 2
        if length(instance) < expected_min_len
            error(
                "DeepSet inference expects instance vector length >= $(expected_min_len), got $(length(instance))."
            )
        end

        f = Float32.(instance[1:instance_size])
        p_bar = Float32.(instance[(instance_size + 1):(2 * instance_size)])
        t = Float32.(instance[(2 * instance_size + 1):(3 * instance_size)])
        p_hat = Float32.(instance[(3 * instance_size + 1):(4 * instance_size)])
        C = Float32(instance[4 * instance_size + 1])
        w = Float32.(instance[(4 * instance_size + 2):(5 * instance_size + 1)])
        gamma = Float32(instance[5 * instance_size + 2])
        x_decision = Float32.(decision)

        function run_deepset_batch(batch_uncertainties)
            num_batch = size(batch_uncertainties, 1)
            row_count = num_batch * instance_size

            x_vars_2d = Matrix{Float32}(undef, row_count, 8)
            xi_vars_2d = Matrix{Float32}(undef, row_count, 8)

            row_idx = 1
            for batch_row in 1:num_batch
                for item_idx in 1:instance_size
                    u_val = Float32(batch_uncertainties[batch_row, item_idx])

                    x_vars_2d[row_idx, 1] = x_decision[item_idx]
                    x_vars_2d[row_idx, 2] = f[item_idx]
                    x_vars_2d[row_idx, 3] = p_bar[item_idx]
                    x_vars_2d[row_idx, 4] = t[item_idx]
                    x_vars_2d[row_idx, 5] = p_hat[item_idx]
                    x_vars_2d[row_idx, 6] = w[item_idx]
                    x_vars_2d[row_idx, 7] = C
                    x_vars_2d[row_idx, 8] = gamma

                    xi_vars_2d[row_idx, 1] = u_val
                    xi_vars_2d[row_idx, 2] = f[item_idx]
                    xi_vars_2d[row_idx, 3] = p_bar[item_idx]
                    xi_vars_2d[row_idx, 4] = t[item_idx]
                    xi_vars_2d[row_idx, 5] = p_hat[item_idx]
                    xi_vars_2d[row_idx, 6] = w[item_idx]
                    xi_vars_2d[row_idx, 7] = C
                    xi_vars_2d[row_idx, 8] = gamma

                    row_idx += 1
                end
            end

            x_scaled_2d = Float32.(Array(instance_scaler.transform(x_vars_2d)))
            xi_scaled_2d = Float32.(Array(uncertainty_scaler.transform(xi_vars_2d)))

            x_vars = Array{Float32}(undef, num_batch, instance_size, 8)
            xi_vars = Array{Float32}(undef, num_batch, instance_size, 8)
            x_mask = ones(Float32, num_batch, instance_size)
            xi_mask = ones(Float32, num_batch, instance_size)

            row_idx = 1
            for batch_row in 1:num_batch
                for item_idx in 1:instance_size
                    @inbounds x_vars[batch_row, item_idx, :] .= x_scaled_2d[row_idx, :]
                    @inbounds xi_vars[batch_row, item_idx, :] .= xi_scaled_2d[row_idx, :]
                    row_idx += 1
                end
            end

            input_dict = Dict(
                "x_vars" => x_vars,
                "xi_vars" => xi_vars,
                "x_mask" => x_mask,
                "xi_mask" => xi_mask,
            )

            raw_output = ml_model(input_dict)["output"]
            output = output_scaler.inverse_transform(raw_output)
            return vec(Float64.(Array(output)))
        end

        all_outputs = Float64[]
        start_idx = 1
        while start_idx <= num_uncertainties
            end_idx = min(start_idx + batch_size - 1, num_uncertainties)
            batch_uncertainties = uncertainties[start_idx:end_idx, :]
            append!(all_outputs, run_deepset_batch(batch_uncertainties))
            start_idx = end_idx + 1
        end

        max_val = maximum(all_outputs)
        idx_max = argmax(all_outputs)
        return Dict(
            "max_objective_value" => max_val,
            "selected_uncertainty" => uncertainties[idx_max, :],
            "objective_values" => all_outputs,
        )
    end

    # Scale the instance (row vector: 1 x D)
    instance_scaled = instance_scaler.transform(reshape(instance, 1, length(instance)))

    # Scale the uncertainties
    uncertainties_scaled = uncertainty_scaler.transform(uncertainties)

    decision_scaled = reshape(decision, 1, length(decision))

    if num_uncertainties <= batch_size
        # Single batch: we can run everything in one shot

        input_dict = Dict(
            "instance"    => Float32.(repeat(instance_scaled, num_uncertainties, 1)),
            "decision"    => Float32.(repeat(decision_scaled, num_uncertainties, 1)),
            "uncertainty" => Float32.(uncertainties_scaled)
        )

        raw_output = ml_model(input_dict)["output"]
        output     = output_scaler.inverse_transform(raw_output)
        
        # Reshape output to a 1D vector (if the model returns Nx1)
        output = vec(Float64.(Array(output)))

        result_dict = Dict(
            "max_objective_value" => maximum(output),
            "selected_uncertainty" => uncertainties[argmax(output), :],
            "objective_values"     => output
        )
        return result_dict

    else
        # Multiple batches
        num_batches     = div(num_uncertainties, batch_size)
        remainder       = mod(num_uncertainties, batch_size)
        batch_outputs   = Float64[]

        for i in 1:num_batches
            start_idx = (i - 1) * batch_size + 1
            end_idx   = i * batch_size

            input_dict = Dict(
                "instance"    => Float32.(repeat(instance_scaled, batch_size, 1)),
                "decision"    => Float32.(repeat(decision_scaled, batch_size, 1)),
                "uncertainty" => Float32.(uncertainties_scaled[start_idx:end_idx, :])  # FIXED
            )

            raw_output = ml_model(input_dict)["output"]
            output     = output_scaler.inverse_transform(raw_output)
            output     = vec(Float64.(Array(output)))  # ensure it's 1D

            append!(batch_outputs, output[:])  # FIXED
        end

        # If there's a remainder, process the last partial batch
        if remainder > 0
            start_idx = num_batches * batch_size + 1
            end_idx   = num_uncertainties

            input_dict = Dict(
                "instance"    => Float32.(repeat(instance_scaled, remainder, 1)),
                "decision"    => Float32.(repeat(decision_scaled, remainder, 1)),
                "uncertainty" => Float32.(uncertainties_scaled[start_idx:end_idx, :])  # FIXED
            )

            raw_output = ml_model(input_dict)["output"]
            output     = output_scaler.inverse_transform(raw_output)
            output     = vec(Float64.(Array(output)))

            append!(batch_outputs, output[:])  # FIXED
        end

        # batch_outputs should now have length == num_uncertainties
        max_val  = maximum(batch_outputs)
        idx_max  = argmax(batch_outputs)

        result_dict = Dict(
            "max_objective_value" => max_val,
            "selected_uncertainty" => uncertainties[idx_max, :],
            "objective_values"     => batch_outputs
        )
        return result_dict
    end
end



###################################################################################################################################
########################################### ML accelerated CCG master phase 1 and phase 2 #########################################


function solve_master_ML_accelerated_CCG(
                                        master_phase1_env, 
                                        instance_size,
                                        master_uncertainty_dict,
                                        f,p_bar,t,p_hat,C,w,gamma, 
                                        instance_scaler,
                                        uncertainty_scaler,
                                        output_scaler,
                                        ml_model,
                                        category
                                        )

    ### the total number of master uncertainties
    num_master_uncertainty = length(master_uncertainty_dict)

    ### convert the uncertainty set to a matrix
    master_uncertainty_matrix = hcat(collect(values(sort((master_uncertainty_dict))))...)'  

    ### formulate the master phase 1 problem
    master_model_phase1 = formulate_master_phase_1(
                                                    master_phase1_env, 
                                                    master_uncertainty_dict, 
                                                    instance_size, f, p_bar, t, p_hat, C, w
                                                )

    master_result_list = []
    ## combine the instance vector of [f, p_bar, t, p_hat, C, w, gamma] and convert the instance vector to a matrix
    #instance = vcat(f, p_bar, t, p_hat, C, w, gamma...)
    strong_corr = 0
    uncorr = 0
    weakly_corr = 0
    if category == :SC
        strong_corr = 1
    elseif category == :UN
        uncorr = 1
    elseif category == :WC
        weakly_corr = 1
    end

    instance = vcat(f, p_bar, t, p_hat, C, w, gamma, strong_corr, uncorr, weakly_corr...)

    for iter_num in 1:num_master_uncertainty

        result_master_dict = OrderedDict()

        optimize!(master_model_phase1)

        index = findall(val -> isapprox(val, 1.0; atol=1E-4), abs.(value.(master_model_phase1[:z])))   ## Find the index of the selected uncertainty
        @assert(length(index) == 1, "TU of z not satisfied => Multiple or no indices selected")
        @assert(isapprox(sum(value.(master_model_phase1[:z])),1, atol=1E-5), "TU of z not satisfied => Sum of z not equal to 1")
        
        for i in 1:length(master_model_phase1[:z])
            @assert(isapprox(value.(master_model_phase1[:z])[i],0,atol=1E-4) || isapprox(value.(master_model_phase1[:z])[i],1,atol=1E-4), "TU of z not satisfied => z not binary")
        end

        decision_phase1 = abs.(value.(master_model_phase1[:X]))
        ua_uncertainty_phase1 = value.(master_model_phase1[:ua])
        z_uncertainty_list = value.(master_model_phase1[:z])

        result_master_dict["iteration"] = iter_num
        result_master_dict["master_decision_phase1"] = decision_phase1
        result_master_dict["selected_uncertainty_phase1"] = ua_uncertainty_phase1
        result_master_dict["z_list_phase1"] = z_uncertainty_list
        result_master_dict["objective_value_phase1"] = objective_value(master_model_phase1)

        ## Predict the second stage decision using the ML model after scaling the instance vector

        master_solution_phase2 = forward_pass_adversarial(
                                                        ml_model,
                                                        instance,
                                                        decision_phase1,
                                                        master_uncertainty_matrix,
                                                        instance_scaler,
                                                        uncertainty_scaler,
                                                        output_scaler
                                                        )
        
        result_master_dict["objective_value_master_second_stage"] = master_solution_phase2["max_objective_value"]
        result_master_dict["selected_uncertainty_phase2"] = master_solution_phase2["selected_uncertainty"]
        result_master_dict["all_phase2_objective_values"] = master_solution_phase2["objective_values"]

        # result_dict = Dict(
        #     "max_objective_value" => max_val,
        #     "selected_uncertainty" => uncertainties[idx_max, :],
        #     "objective_values"     => batch_outputs
        # )
        
        push!(master_result_list, result_master_dict)

        ### check if the uncertainty selected by phase 1 and phase 2 are the same, if they are same then break
        ua_diff = abs.(result_master_dict["selected_uncertainty_phase1"] - result_master_dict["selected_uncertainty_phase2"])
        ua_diff_sum = sum(ua_diff)
        if isapprox(ua_diff_sum, 0; atol=1e-4)
            # println("The selected uncertainty in the first stage is the same as the selected uncertainty in the second stage")
            break
        end
       
        ### comparing the uncertainties in this manner removes the index errors
        @constraint(master_model_phase1, master_model_phase1[:z][index[1]] == 0)
    end
    return master_result_list
end
# ####################################################################################################################################

true
