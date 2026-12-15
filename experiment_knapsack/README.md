# Knapsack benchmark

This module contains the robust-knapsack formulation and model interface used for LG-CCG. Commands below run from the repository root.

The [504-case result CSV](../results/incumbents_at_stop_20261213/all504_incumbents.csv) contains full-domain objective intervals and original algorithm times. Use `reported_reward_lower`, `reported_reward_upper`, and `reported_native_online_seconds` for all 504 saved incumbents. Original status and acceptance fields retain their recorded meanings.

```sh
python examples/summarize_results.py
python -m reproduce report-incumbents --check
python -m unittest reproduce.test_knapsack_contracts -q
```

These commands launch no training, inference, or optimization. The 14 KS contract tests exercise the public policy/controller with synthetic original-model adapter responses, checking budget B, accuracy, audit and handoff requirements, master-call caps, and deadline behavior.

## Native implementation

| Role | Path relative to this module |
|---|---|
| Primary entrypoint | `scripts/cnas_ks_budget_tuning_20261209_v1/entry.jl` |
| Native implementation | `src/cnas_ks_budget_tuning_20261209_v1/` |
| Public policy/controller | `../experiments/cnas_ks_budget_tuning_20261209_v1/` |
| Pretrained models | `artifacts/second_stage_deepset/deepset_v15p1_solver_ready/knapsack_v15p1_scaleaware_rank_20260901/` |

The published setting uses 504 instances, target 5/max 16 scenarios, five search rounds, eight total/three per-invocation master calls, one routine admission, and 600 online seconds. The [KS inventory](../reproduce/protocols/knapsack_primary.json) lists its input paths and hashes.

Fresh native cases use `python -m reproduce.native prepare ks`, then `validate` and `run` with the generated protocol. Preparation and validation perform no numerical launch; `run` invokes Julia and optimization. See [Reproducibility](../docs/REPRODUCIBILITY.md) for a complete command example.

Native execution requires Windows, Julia 1.12.4 with the root Julia environment, the configured Python bridge, and licensed Gurobi 13.0.3. Fresh protocols bind the installed executables and current inputs/models/sources; package configuration and licensing must be checked separately. Use a new `runs/` destination for each case.

Versioned helper paths remain where the numerical implementation imports them. They do not change the public method name, LG-CCG. [Training](../training/README.md) provides the original 500-instance/250,000-label corpus through a checksummed public release download, plus the included split inventories, scalers, warm model weights, and concrete inference/retraining commands. Historical optimizer/RNG resume states are not supplied; fresh training does not promise byte-identical checkpoints.
