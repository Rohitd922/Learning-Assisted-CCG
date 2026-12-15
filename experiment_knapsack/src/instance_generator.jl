using Random
using JuMP
using GLPK
using Distributions
using DataFrames
using CSV
using Dates
using Base.Filesystem
using Gurobi    
using Base.Filesystem
using DataStructures
###########################################################################################################


"""
    generate_numbers(lower::Float64, upper::Float64, num::Int)

Generate an array of random numbers within a specified range.

# Arguments
- `lower::Float64`: The lower bound of the range.
- `upper::Float64`: The upper bound of the range.
- `num::Int`: The number of random numbers to generate.

# Returns
- `Array{Float64, 1}`: An array of random numbers within the specified range.
"""

function generate_numbers(lower, upper, num::Int)
    if isa(lower, Number) && isa(upper, Number)
        return lower .+ (upper - lower) .* rand(num)
    elseif isa(lower, Number) && isa(upper, AbstractVector)
        # Generate a random number for each element of the upper vector.
        return [rand(Uniform(lower, upper[i])) for i in 1:num]
    elseif isa(lower, AbstractVector) && isa(upper, AbstractVector)
        return [rand(Uniform(lower[i], upper[i])) for i in 1:num]
    else
        error("Mismatched lower/upper arguments.")
    end
end

############################################################################################################

"""
    generate_scenarios(seed::Int=123, budget::Float64, instance_size::Int, N::Int)

Generate random numbers that sum up to a given limit representing the budget uncertainty.

# Arguments
- `seed::Int`: The seed for reproducibility.
- `budget::Float64`: The sum limit for each scenario vector.
- `instance_size::Int`: The number of random numbers in each scenario vector (instance_size of knapsack).
- `N::Int`: The number of scenario vectors to generate.

# Returns
- `scenario_vectors::Array{Float64, 2}`: An array of scenario vectors, where each vector contains random numbers that sum up to the given limit.
"""
function generate_scenarios(seed::Int, budget::Float64, instance_size::Int, N::Int)
    # Set the seed for reproducibility
    Random.seed!(seed)
    # Array to store the scenario vectors
    scenario_vectors = Array{Float64, 2}(undef, N, instance_size)
    
    for i in 1:N
        # Generate parameters for the Dirichlet distribution
        α = ones(Float64, instance_size)
        
        # Sample from the Dirichlet distribution
        samples = rand(Dirichlet(α))
        
        # Scale the samples to ensure the sum constraint
        scaled_samples = samples .* budget
        scaled_sum = sum(scaled_samples)
        
        # If the sum exceeds the limit, scale down the samples proportionally
        while scaled_sum > budget
            scaled_samples .= scaled_samples .* (budget / scaled_sum)
            scaled_sum = sum(scaled_samples)
        end
        
        scenario_vectors[i, :] = round.(scaled_samples, digits=4)
    end

    return scenario_vectors
end

"""
    sample_budgeted_box_vector!(rng, n, total_budget)

Sample one uncertainty vector in the budgeted uncertainty set:
    0 <= xi_i <= 1, sum(xi) = total_budget
"""
function sample_budgeted_box_vector!(rng::AbstractRNG, n::Int, total_budget::Float64)
    if n <= 0
        error("instance_size must be positive.")
    end
    if total_budget < -1e-12 || total_budget > n + 1e-12
        error("total_budget=$(total_budget) must satisfy 0 <= total_budget <= n=$(n).")
    end

    remaining = clamp(total_budget, 0.0, n * 1.0)
    vec = zeros(Float64, n)
    perm = randperm(rng, n)

    for pos in 1:n
        idx = perm[pos]
        rest = n - pos
        lower = max(0.0, remaining - rest * 1.0)
        upper = min(1.0, remaining)

        if upper <= lower + 1e-12
            value = lower
        else
            value = rand(rng) * (upper - lower) + lower
        end

        vec[idx] = value
        remaining -= value
    end

    if abs(remaining) > 1e-8
        vec[perm[end]] = clamp(vec[perm[end]] + remaining, 0.0, 1.0)
    end

    return vec
end

"""
    generate_scenarios_budgeted_box(seed, budget, instance_size, N; ...)

Generate uncertainty scenarios consistent with the RO budgeted set:
    U = {xi in [0,1]^n : sum(xi) <= budget}
"""
function generate_scenarios_budgeted_box(
    seed::Int,
    budget::Float64,
    instance_size::Int,
    N::Int;
    boundary_probability::Float64=0.5,
    interior_sum_fraction_bounds::Tuple{Float64, Float64}=(0.0, 1.0),
)
    Random.seed!(seed)
    scenario_vectors = Array{Float64, 2}(undef, N, instance_size)

    if instance_size <= 0
        error("instance_size must be positive.")
    end
    if budget < 0 || budget > instance_size
        error("budget must satisfy 0 <= budget <= instance_size.")
    end
    if !(0.0 <= boundary_probability <= 1.0)
        error("boundary_probability must be in [0, 1].")
    end

    low_frac, high_frac = interior_sum_fraction_bounds
    if low_frac < 0 || high_frac <= 0 || low_frac > high_frac
        error("interior_sum_fraction_bounds must satisfy 0 <= low <= high and high > 0.")
    end

    for i in 1:N
        use_boundary = rand() <= boundary_probability
        total_sum = budget
        if !use_boundary
            low_sum = clamp(low_frac * budget, 0.0, budget)
            high_sum = clamp(high_frac * budget, 0.0, budget)
            if high_sum > low_sum + 1e-12
                total_sum = rand(Uniform(low_sum, high_sum))
            else
                total_sum = low_sum
            end
        end

        vec = sample_budgeted_box_vector!(Random.GLOBAL_RNG, instance_size, total_sum)

        # Defensive projection for floating-point drift.
        vec .= clamp.(vec, 0.0, 1.0)
        sum_vec = sum(vec)
        if sum_vec > budget + 1e-9
            scale = budget / sum_vec
            vec .*= scale
        end
        scenario_vectors[i, :] = vec
    end

    return scenario_vectors
end
#############################################################################################################

"""
Calculate the capacity of a knapsack and generate random data for the knapsack problem.

# Arguments
- `I::Int`: The number of items in the knapsack.
- `R::Int`: The range of weights and profits for the items.
- `H::Int`: The height of the knapsack.
knapsack_instances(
        category::Symbol = :UN, 
        seed::Int = 1, 
        I::Int = 10, 
        R::Int = 1000, 
        H::Int = 100, 
        scenarios::Function = generate_scenarios;
        train::Bool = true, 
        num_scenarios::Int = 10
    )

Generate knapsack instances for one of the Pisinger-inspired categories: 
:UN = uncorrelated, :WC = weakly correlated, :ASC = almost strongly correlated, :SC = strongly correlated

Returns a dictionary with the following keys:
  - "C": knapsack capacity
  - "w": weights  (vector of length I)
  - "p_bar": nominal profits  (vector of length I)
  - "p_hat": degradation magnitudes (vector of length I)
  - "t": repair capacity (vector of length I)
  - "f": outsource costs (vector of length I)
  - "budget_uncertainity_parameter": Γ (uncertainty budget)
  - "h": chosen from {40,80}
  - "delta": chosen from {0.1,0.5,1}
  - "profit_downlim", "profit_uplim": bounds used to generate p_hat
  - "Matrix_of_Xi": scenario matrix of shape (num_scenarios × I) if `train=true`

"""
function knapsack_instances(
    category::Symbol = :UN,
    seed::Int=1,
    I::Int=10,
    R::Int=1000,
    H::Int=100,
    scenarios::Function=generate_scenarios;
    train::Bool=true,
    num_scenarios::Int=10,
    sample_gamma_for_training::Bool=true,
    gamma_fraction_bounds::Tuple{Float64, Float64}=(0.95, 1.0),
)

    Random.seed!(seed)

    # Weights always in [1, R] (same as your uncorrelated approach)
    weights = generate_numbers(1, R, I)
    
    # Choose h and δ at random from the sets given
    h     = [40, 80][rand(1:2)]
    delta = [0.1, 0.5, 1][rand(1:3)]
    
    # === 1) Generate nominal profits p_bar based on category ===
    if category == :UN
        # Uncorrelated
        profits_nominal = generate_numbers(1, R, I)
    elseif category == :WC
        # Weakly Correlated: p_i in [max(0.00001, w_i - R/20), w_i + R/20]
        profits_nominal = Float64[]
        for i in 1:I
            low  = max(0.00001, weights[i] - R/20)
            high = weights[i] + R/20
            push!(profits_nominal, rand(Uniform(low, high)))
        end
    elseif category == :ASC
        # Almost Strongly Correlated: p_i in [w_i + R/10 - R/1000, w_i + R/10 + R/1000]
        profits_nominal = Float64[]
        for i in 1:I
            low  = weights[i] + R/10 - R/1000
            high = weights[i] + R/10 + R/1000
            push!(profits_nominal, rand(Uniform(low, high)))
        end
    elseif category == :SC
        # Strongly Correlated: p_i = w_i + R/10
        profits_nominal = [w_i + R/10 for w_i in weights]
    else
        error("Unknown category: $category. Must be :UN, :WC, :ASC, or :SC.")
    end
    
    # === 2) Generate p_hat ∈ [p_i(1 - δ)/2, p_i(1 + δ)/2] ===
    profit_downlim = (profits_nominal .* (1 - delta)) ./ 2
    profit_uplim   = (profits_nominal .* (1 + delta)) ./ 2
    profits_degradation = generate_numbers(profit_downlim, profit_uplim, I)
    
    # === 3) Generate outsource cost f_i ∈ [1.1 p_i, 1.5 p_i] ===
    f_min = 1.1 .* profits_nominal
    f_max = 1.5 .* profits_nominal
    outsource_cost = generate_numbers(f_min, f_max, I)
    
    # === 4) Generate repair capacity t_i (denoted 'additional_units' in your code) ===
    t_vec = similar(weights)
    if category == :UN
        # UN: t_i in [1, w_i]
        t_vec = generate_numbers(1, weights, I)
    elseif category == :WC
        # WC: t_i in [0.5 p_hat_i - R/40, 0.5 p_hat_i + R/40]
        for i in 1:I
            low  = 0.5*profits_degradation[i] - R/40
            high = 0.5*profits_degradation[i] + R/40
            t_vec[i] = rand(Uniform(low, high))
        end
    elseif category == :ASC
        # ASC: t_i in [0.5 p_hat_i + w_i/10 - R/1000, 0.5 p_hat_i + w_i/10 + R/1000]
        for i in 1:I
            low  = 0.5*profits_degradation[i] + weights[i]/10 - R/1000
            high = 0.5*profits_degradation[i] + weights[i]/10 + R/1000
            t_vec[i] = rand(Uniform(low, high))
        end
    elseif category == :SC
        # SC: t_i = 0.5 p_hat_i + w_i/10
        for i in 1:I
            t_vec[i] = 0.5*profits_degradation[i] + weights[i]/10
        end
    end
    
    # === 5) Compute knapsack capacity C = round( sum(w) * h/(H+1) ) ===
    capacity = round(sum(weights) * h/(H+1), digits=6)
    
    # === 6) Compute the budget uncertainty Γ (and optionally create scenario matrix) ===
    budget_uncern_parameter = [0.1, 0.15, 0.2][rand(1:3)] * I
    
    # Package everything
    info = Dict(
        "C" => capacity,
        "w" => weights,
        "p_bar" => profits_nominal,
        "p_hat" => profits_degradation,
        "t" => t_vec,
        "f" => outsource_cost,
        "budget_uncertainity_parameter" => budget_uncern_parameter,
        "h" => h,
        "delta" => delta,
        "profit_downlim" => profit_downlim,
        "profit_uplim"   => profit_uplim
    )

    # If training scenarios are requested, generate them
    if train
        gamma = budget_uncern_parameter
        if sample_gamma_for_training
            low_frac, high_frac = gamma_fraction_bounds
            if low_frac <= 0 || high_frac <= 0 || low_frac > high_frac
                error("gamma_fraction_bounds must satisfy 0 < low <= high.")
            end
            gamma_low = low_frac * budget_uncern_parameter
            gamma_high = high_frac * budget_uncern_parameter
            gamma = generate_numbers(gamma_low, gamma_high, 1)[1]
        end
        itemized_profit_uncertainity_matrix = scenarios(seed, gamma, I, num_scenarios)
        info["Matrix_of_Xi"] = itemized_profit_uncertainity_matrix
        info["sampled_gamma"] = gamma
    end

    return info
end

# function knapsack_instances(seed::Int=1, I::Int=10, R::Int=1000,  H::Int=100, scenarios::Function=generate_scenarios; train::Bool=true, num_scenarios::Int=10)

#     Random.seed!(seed)
#     # Generate random weights and profits for the items
#     weights = generate_numbers(1, R, I)                                                          #rand(1:R, I)
#     profits_nominal = generate_numbers(1, R, I)                                                  #rand(1:R, I)
    
#     # Generate random values for other variables
#     h = [40, 80][rand(1:2)]
#     delta = [0.1, 0.5, 1][rand(1:3)]

#     profit_downlim = profits_nominal .* (1 - delta) / 2
#     profit_uplim = profits_nominal .* (1 + delta) / 2

#     #profits_degradation = round.([rand(profit_downlim[i]:profit_uplim[i]) for i in 1:I], digits=6)
#     profits_degradation = generate_numbers(profit_downlim, profit_uplim, I)
#     capacity = round(sum(weights) * h/(H+1), digits=6)

#     #additional_units = round.([rand(1:weights[i]) for i in 1:I], digits=6)
#     additional_units = generate_numbers(1, weights, I)
#     #outsource_cost = round.([rand(1.1 *profits_nominal[i] : 1.5 * profits_nominal[i]) for i in 1:I], digits=6)
#     outsource_cost = generate_numbers(1.1 * profits_nominal, 1.5 * profits_nominal, I)

#     budget_uncern_parameter = [0.1, 0.15, 0.2][rand(1:3)] * I

#     # Generate scenarios for the budget uncertainity, we will use the Dirichlet distribution and since sum is less than gamma, we will generate values between 0.8budget_uncern_parameter and budget_uncern_parameter uniformly
#     info = Dict("C" => capacity, 
#                 "w" => weights, 
#                 "p_bar" => profits_nominal, 
#                 "p_hat" => profits_degradation, 
#                 "t" => additional_units, 
#                 "f" => outsource_cost, 
#                 "budget_uncertainity_parameter" => budget_uncern_parameter, 
#                 "h" => h, 
#                 "delta" => delta, 
#                 "profit_downlim" => profit_downlim, 
#                 "profit_uplim" => profit_uplim)

#     if train
#         gamma = generate_numbers(0.95 * budget_uncern_parameter,budget_uncern_parameter,1)[1]         #rand(0.95*budget_uncern_parameter:budget_uncern_parameter)
#         itemized_profit_uncertainity_matrix = scenarios(seed, gamma, I, num_scenarios)
#         info["Matrix_of_Xi"] = itemized_profit_uncertainity_matrix
#     end

#     return info 
# end



#############################################################################################################
# # Two Stage Knapsack RO problem

# The approach is to fix the first stage decisions, this is done by solving a MIP in x by completly ignoring the uncertainities and y               
# Then Dirchlet distribution is used to generate budget uncertainities for each profit              
# The orginal problem reduces to a another MIP in y, where x and uncertainities are fixed: The objective of the this problem represents                  
# the vakue of NN model with  x, problem instance values and uncertainties are the input

"""
    solve_knapsack(model, weights, profits, capacity; verbose=false)
    
"""
function solve_knapsack(model, weights, profits, capacity; verbose=false)
    n = length(weights)
    # Set the verbose parameter
    
    # Create binary decision variables
    @variable(model, x[1:n], Bin)
    
    # Set objective function
    @objective(model, Max, sum(profits[i] * x[i] for i in 1:n))
    
    # Add constraint: total weight should not exceed capacity
    @constraint(model, sum(weights[i] * x[i] for i in 1:n) <= capacity)
    
    # Solve the model
    optimize!(model)
    
    # Get the optimal solution
    solution = Dict()
    solution["objective_value"] = objective_value(model)
    solution["selected_items"] = value.(x) #[i for i in 1:n if value(x[i]) > 0.5]
    
    return solution
end

#############################################################################################################

"""
    second_stage(X, info)

The `second_stage` function solves a second-stage optimization problem for a knapsack problem.

# Arguments
- `X`: A vector of binary decision variables representing the first-stage solution.
- `info`: A dictionary containing the problem information including the following keys:
    - `"f"`: A vector of first-stage objective function coefficients.
    - `"p_bar"`: A vector of first-stage constraint coefficients.
    - `"p_hat"`: A vector of second-stage constraint coefficients.
    - `"t"`: A vector of second-stage constraint coefficients.
    - `"C"`: The capacity constraint.
    - `"Xi"`: A vector of uncertainty values.
    - `"w"`: A vector of weights.

# Returns
- `solution`: A dictionary containing the optimal solution with the following keys:
    - `"objective_value"`: The objective value of the second-stage problem.
    - `"y"`: A vector of binary decision variables representing the second-stage solution.
    - `"r"`: A vector of binary decision variables representing an intermediate variable.
    - `"x"`: A vector of binary decision variables representing the first-stage solution.

"""
function second_stage(model, X, p_bar, p_hat, t, f, C, uncertainty, w, verbose=false)

    n = length(X)
    
    # Create binary decision variables
    #@variable(model, x[1:n], Bin) 
    @variable(model, y[1:n], Bin)
    @variable(model, r[1:n], Bin) 
    

    # Set objective function

    @objective(model, Min, (sum((p_hat[i] * uncertainty[i] - f[i]) * y[i] - p_hat[i] * uncertainty[i] * r[i] for i in 1:n)))

    # Add constraint: Select y if x is selected, 
    ## Fix to the first stage solution, the selected X is only used to maintain feasibility for the second stage
    # @constraint(model, [i in 1:n], x[i] == X[i])

    # Add constraint: Select y if x is selected
    @constraint(model, [i in 1:n], y[i] <= X[i])

    # Add constraint: select r if y is selected
    @constraint(model, [i in 1:n], r[i] <= y[i])

    # Add constraint: total weight should not exceed capacity
    @constraint(model, sum(t[i] * r[i] + w[i] * y[i] for i in 1:n) <= C)
    
    # Solve the model

    optimize!(model)

    # Get the optimal solution
    solution = Dict()   
    solution["ss_objective_value"] = objective_value(model)
    solution["y"] = value.(y) #[i for i in 1:n if value(y[i]) > 0.5]
    solution["r"] = value.(r) #[i for i in 1:n if value(r[i]) > 0.5]
    solution["x"] = value.(X) #[i for i in 1:n if value(r[i]) > 0.5]
    solution["fs_objective_value"] = sum((f[i] - p_bar[i]) * X[i] for i in 1:n)   #### add to the solution the first stage objective value
    solution["total_objective_value"] = solution["fs_objective_value"] + solution["ss_objective_value"] 
    return solution
end

#############################################################################################################

"""
    ss_per_instances(fs_model_env, ss_model_env, folder_location, seed, num_items, num_scenarios, capacity_reduction_list, instance, solve_knapsack)

Solve the knapsack problem for multiple instances and save the results to a CSV file.

# Arguments
- `fs_model_env`: The environment for the first-stage model solver.
- `ss_model_env`: The environment for the second-stage model solver.
- `folder_location`: The folder location to save the output CSV file.
- `seed`: The seed for reproducibility.
- `num_items`: The number of items in the knapsack.
- `num_scenarios`: The number of scenarios to generate.
- `capacity_reduction_list`: A list of capacity reduction factors.
- `knapsack_type::Symbol`: The type of knapsack problem to generate (default is `:UN` for uncorrelated). :UN, :WC, :ASC, or :SC.
- `instance`: A function to generate knapsack instances.
- `solve_knapsack`: A function to solve the knapsack problem.

# Returns
- None: The function saves the results to a CSV file.
"""
function second_stage_per_instances(
    fs_model_env, 
    ss_model_env, 
    folder_location, 
    seed, 
    num_items, 
    num_scenarios, 
    capacity_reduction_list=[0.75, 0.775, 0.8,  0.825, 0.85, 0.875, 0.90, 0.925, 0.95, 0.975, 1], 
    knapsack_type::Symbol=:UN,
    instance::Function=knapsack_instances, 
    solve_knapsack::Function=solve_knapsack;
    gamma_value_source::Symbol=:budget,
    include_uncertainty_audit::Bool=false,
)

    # Generate random data for the knapsack problem
    #info = knapsack_instances(seed, num_items; train=true, num_scenarios=num_scenarios)
    info = instance(knapsack_type, seed, num_items; train=true, num_scenarios=num_scenarios)
    # Initialize an empty list to store output dictionaries
    output_list = []
    p_bar = info["p_bar"]
    p_hat=info["p_hat"]
    t = info["t"]
    f = info["f"]
    C = info["C"]
    uncertainty = info["Matrix_of_Xi"]
    w = info["w"]
    budget_gamma = info["budget_uncertainity_parameter"]
    sampled_gamma = get(info, "sampled_gamma", budget_gamma)
    gamma = budget_gamma
    if gamma_value_source == :sampled
        gamma = sampled_gamma
    elseif gamma_value_source != :budget
        error("gamma_value_source must be :budget or :sampled")
    end
    # Create a model for the first stage problem
    
    # Iterate over the capacity reduction factors
    for reduction in capacity_reduction_list
        # Solve the first stage knapsack problem
        fs_model = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(fs_model_env)))
        set_optimizer_attribute(fs_model, "OutputFlag", 0)
        solution = solve_knapsack(fs_model, w, p_bar, C * reduction)

        for i in 1:num_scenarios
            X = solution["selected_items"]
            # Solve the second stage problem
            ss_model = Model(optimizer_with_attributes(() -> Gurobi.Optimizer(ss_model_env)))
            set_optimizer_attribute(ss_model, "OutputFlag", 0)
            second_stage_solution = second_stage(ss_model, X, p_bar, p_hat, t, f, C, uncertainty[i,:], w)

            r=second_stage_solution["r"]
            y=second_stage_solution["y"]
            x=second_stage_solution["x"]
            ss_obj=second_stage_solution["ss_objective_value"]
            fs_obj=second_stage_solution["fs_objective_value"]
            total_obj = second_stage_solution["total_objective_value"]
            output = Dict(
                "p_bar" => p_bar,
                "p_hat" => p_hat,
                "t" => t,
                "f" => f,
                "uncertainty" => uncertainty[i, :],
                "w" => w,
                "first_stage_obj" => fs_obj,
                "r" => r,
                "y" => y,
                "x" => x,
                "second_stage_obj" => ss_obj,
                "total_obj" => total_obj,
                "Reduced Capacity" => C * reduction,
                "original_capacity" => C,
                "gamma" => gamma,
                "seed" => seed,
            )
            if include_uncertainty_audit
                current_uncertainty = uncertainty[i, :]
                output["gamma_budget"] = budget_gamma
                output["gamma_sampled"] = sampled_gamma
                output["uncertainty_sum"] = sum(current_uncertainty)
                output["uncertainty_max"] = maximum(current_uncertainty)
                output["uncertainty_min"] = minimum(current_uncertainty)
            end
            push!(output_list, output)
        end

    end

        # Check if the folder exists, if not, create it
    df = DataFrame(output_list)
    # if !isdir(folder_location)
    #     println("Folder does not exist; creating folder: ", folder_location)
    #     mkpath(folder_location)
    # end
    
    #Generate a timestamp for the filename
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    
    #Construct the filename with the timestamp and seed
    filename = "opt_$seed-$timestamp.csv"
    filename = joinpath(folder_location, filename)
    #Save the DataFrame to CSV
    CSV.write(filename, df)
end

true
