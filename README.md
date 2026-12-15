# Learning Assisted CCG

Code and supporting artifacts for reproducing the experiments and computational claims in *Accelerating Column-and-Constraint Generation through Learning-Guided Scenario Selection and Adversarial Search*.

The method is **LG-CCG**. This repository contains the published robust-knapsack and capital-budgeting benchmarks, pretrained models, result tables, analysis, and native implementations.

## Check the published results

Python 3.11+ and its standard library are sufficient:

```sh
git -c core.longpaths=true clone https://github.com/Rohitd922/Learning-Assisted-CCG.git
cd Learning-Assisted-CCG
python -m reproduce verify --assets
python -m reproduce report-incumbents --check
python analysis/reproduce_claims.py --check
python examples/summarize_results.py
python -m unittest reproduce.test_reproduce reproduce.test_incumbents reproduce.test_knapsack_contracts reproduce.test_native -q
```

These commands check distributed artifacts and recompute summaries from retained observations without training, inference, or optimization. The 34 tests cover reporting/export, public KS numerical contracts, and fresh native-protocol validation.

| Location | Contents |
|---|---|
| [KS 504-case results](results/incumbents_at_stop_20261213/all504_incumbents.csv) | Full-domain objective intervals and original algorithm times |
| [CB 250-case comparisons](results/capital_budgeting_250_export_20261214/capital_budgeting_250_comparisons.csv) | LG-CCG and reference decisions evaluated on a common finite domain |
| [Knapsack](experiment_knapsack/README.md) / [Capital budgeting](experiment_capital_budgeting/README.md) | Native implementation and model interfaces |
| [Computational claim checks](analysis/reproduce_claims.py) | Reanalysis of the supplied numerical evidence |
| [Figure generator](analysis/figures/generate.py) | Plots from the retained numerical data |
| [Reproduction tools](reproduce/README.md) | Catalog, checksum verification, reporting, and code/data export |

Use KS `reported_reward_lower`, `reported_reward_upper`, and `reported_native_online_seconds` for all 504 objective/time observations. Original status and acceptance columns retain their recorded meaning. The [CB column definitions](results/capital_budgeting_250_export_20261214/README.md) explain its finite evaluation domain, exact-decision ties, and timing conventions.

## Run a fresh native case

[Reproducibility](docs/REPRODUCIBILITY.md) gives the Python 3.11, Julia, and licensed Gurobi setup and concrete `python -m reproduce.native prepare`, `validate`, and `run` examples. Preparation binds the current code, one input, models, and local executables to a new protocol under `runs/`. Only `run` launches numerical work; the retained process and clock implementation requires Windows.

The two files under [reproduce/protocols/](reproduce/protocols/) are benchmark input inventories. New runs use freshly prepared public protocols. Installed runtimes, solver licenses, complete training corpora, and full raw execution archives are external. See [Training](training/README.md) for the retained training scripts and their additional data requirements.

Legacy `DLA-CCG`, `CNAS`, `final`, and `dla_ccg_*` identifiers remain in versioned implementation paths and recorded data. They preserve imports, model compatibility, and observation identities; the public method name is LG-CCG.

```sh
python -m reproduce export --output dist/code_companion
```

Export validates selected code, data, and evidence and requires a fresh destination. See [Contributing](docs/CONTRIBUTING.md) and [Repository tracking](docs/REPOSITORY_TRACKING.md) before changing registered artifacts.

Original code uses the [MIT License](LICENSE). [Third-party notices](THIRD_PARTY_NOTICES.md) describe upstream material and dependencies. See [Citation](CITATION.md) when using the work.
