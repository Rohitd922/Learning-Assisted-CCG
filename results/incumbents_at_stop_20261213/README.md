# Knapsack incumbent data

The primary CSV preserves the original observation columns.
Use `reported_reward_lower`, `reported_reward_upper` and
`reported_native_online_seconds` for saved feasible incumbent values and the
original elapsed algorithm times. Original native acceptance flags and stop
statuses describe their original runs and remain unchanged.

The reported reward intervals use independently checked full-domain evaluations
of fixed first-stage decisions. They do not certify global optimality of those
decisions. Independent postprocessing costs remain separate from algorithm time.

`policy_provenance.json` records source and proof bindings. `report.json` and
the plot data are derived by the solver-free `reproduce.incumbents` module.
Run `python -m reproduce report-incumbents --check` from the repository root.

Frozen implementation paths and legacy DLA-CCG labels refer to the method
named LG-CCG in the final paper. They retain their original scientific identity.
