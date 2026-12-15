"""Return the highest-objective endpoint from completed LP-ascent restarts."""
function select_best_lp_ascent_restart(restart_solutions)
    isempty(restart_solutions) && error("LP-ascent produced no restart solutions.")
    best_index = argmax(Float64(record["objective"]) for record in restart_solutions)
    best_record = restart_solutions[best_index]
    return (
        objective = Float64(best_record["objective"]),
        uncertainty = copy(Float64.(best_record["xi_uncertainty"])),
        restart = Int(best_record["restart"]),
    )
end
