# Capital-budgeting benchmark

This module contains the capital-budgeting formulation, neural surrogate, and native implementation used in the LG-CCG paper. Commands below run from the repository root.

The [250-case comparison CSV](../results/capital_budgeting_250_export_20261214/capital_budgeting_250_comparisons.csv) has one row per project count and seed, including LG-CCG, Neur2RO, and K10 objective intervals and original algorithm times. Its [column definitions](../results/capital_budgeting_250_export_20261214/README.md) define the comparison and explain missing archived termination-status fields.

```sh
python examples/summarize_results.py
python -m reproduce verify --assets
```

These inspect retained results without optimization. The values use the original fractional budgets and adaptive recourse on a common finite scenario union. They are finite-domain comparisons rather than full-box optimality certificates; archived method times retain their original boundaries and environments.

## Native implementation

| Role | Path relative to this module |
|---|---|
| Entry point | `scripts/49_run_runtime_instance_20261205_v5.py` |
| Native controller | `src/capital_budgeting/runtime_solver_20261205_v5.py` |
| Original recourse | `src/capital_budgeting/runtime_recourse_20261205_v5.py` |
| Formulation | `src/capital_budgeting/problem.py` |
| Shared orchestration | `../experiments/cnas_runtime_20261205_v5/` |
| Pretrained model | `artifacts/deepset/capital_v18_scaleaware_rank_20260918/` |

The paper covers 250 instances with target 8/max 16 scenarios and a 600-second online budget. `python -m reproduce list` locates the retained protocol. Native scripts use equivalent revenue and adverse-loss conventions; preserve the recorded sign and feasibility definitions.

Native execution requires the numerical Python environment and licensed Gurobi 13.0.3. Prepare a fresh single-case configuration with the public runner:

```sh
python -m reproduce.native prepare cb --input experiment_capital_budgeting/data/benchmarks/CB_n10_xi4_s1 --protocol runs/cb_seed1/protocol.json --output runs/cb_seed1/native
python -m reproduce.native validate --protocol runs/cb_seed1/protocol.json
```

Preparation and validation do not start optimization. On the documented Windows environment, `python -m reproduce.native run --protocol runs/cb_seed1/protocol.json` explicitly starts a fresh run. Original observations are preserved. Internal campaign planning and historical operator-authority records are not distributed.

V1/V5/V21/V22 source dependencies remain because current package imports, original builders, or hash checks use them. Benchmark inputs, pretrained and warm model weights, scalers, the original 500-instance/250,000-label training corpus, and its split inventory are included. [Training](../training/README.md) gives inference and fresh retraining commands and explains the unresolved historical MSE optimizer. Installed runtimes, licenses, and optimizer/RNG resume states are not supplied.

See [Reproducibility](../docs/REPRODUCIBILITY.md) for setup, solver-free tests, and execution requirements.
