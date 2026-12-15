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
python -m training.assets verify
python -m training.verify_capital_optimizer --check
python analysis/check_cb_master_evidence.py --check
python analysis/reproduce_claims.py --check
python examples/summarize_results.py
python -m unittest discover -s reproduce -t . -q
python -m unittest discover -s training -t . -q
```

These commands check distributed artifacts and recompute summaries from retained observations without training, inference, or optimization. The regression checks cover reporting/export, numerical contracts, fresh native protocols, original observation identities, and training-asset coverage.

| Location | Contents |
|---|---|
| [KS 504-case results](results/incumbents_at_stop_20261213/all504_incumbents.csv) | Full-domain objective intervals and original algorithm times |
| [CB 250-case comparisons](results/capital_budgeting_250_export_20261214/capital_budgeting_250_comparisons.csv) | LG-CCG and reference decisions evaluated on a common finite domain |
| [Knapsack](experiment_knapsack/README.md) / [Capital budgeting](experiment_capital_budgeting/README.md) | Native implementation and model interfaces |
| [Computational claim checks](analysis/reproduce_claims.py) | Reanalysis of the supplied numerical evidence |
| [Figure generator](analysis/figures/generate.py) | Plots from the retained numerical data |
| [Reproduction tools](reproduce/README.md) | Catalog, checksum verification, reporting, and code/data export |

Use KS `reported_reward_lower`, `reported_reward_upper`, and `reported_native_online_seconds` for all 504 objective/time observations. Original status and acceptance columns retain their recorded meaning. The [CB column definitions](results/capital_budgeting_250_export_20261214/README.md) explain its finite evaluation domain, exact-decision ties, and timing conventions.

## Public assets and reproduction scope

| Asset | Knapsack (KS) | Capital budgeting (CB) |
|---|---|---|
| Benchmark inputs and per-case results | 504 cases, included | 250 cases, included |
| Analysis and figure scripts | Included | Included |
| Pretrained inference models and scalers | Included for seven sizes | Selected epoch-17 model, included |
| Training instances and recourse labels | 500 instances / 250,000 rows in a [checksum-bound public release archive](https://github.com/Rohitd922/Learning-Assisted-CCG/releases/download/training-data-v1/knapsack_v9_training_data.zip) | 500 instances / 250,000 rows in [five included NPZs](experiment_capital_budgeting/data/training/run_2026-08-22_03-11-36_tag_paper_distribution_exact_total_objective_v002/) |
| Training split records | Original 399/101 instance membership, included | 400/50/50 membership reconstructed from the recorded split seed, included |
| Original warm checkpoints and training scripts | Included | Included |

The benchmark cases are separate from the generated training instances. Check [training/assets.json](training/assets.json) for corpus identities and individual file hashes; `python -m training.assets verify` checks included training assets without numerical dependencies. KS extraction checks every original CSV byte against the training contract. Original optimizer/resume/RNG state and a source-bound record of CB MSE pretraining are incomplete, so bit-identical historical retraining and regenerated label-file bytes are not guaranteed. Existing observations remain unchanged; fresh optimization produces new results and host-dependent times.

For a fixed-input neural inference demonstration after installing the [numerical environment](docs/REPRODUCIBILITY.md), use `python -m training.inference ks` or `python -m training.inference cb`. These score a zero decision and zero scenario using a supplied benchmark input, launch no optimization, and report predictions rather than certified objectives. Training data are unnecessary for inference.

## Run a fresh native case

[Reproducibility](docs/REPRODUCIBILITY.md) gives the Python 3.11, Julia, and licensed Gurobi setup and concrete `python -m reproduce.native prepare`, `validate`, and `run` examples. Preparation binds the current code, one input, models, and local executables to a new protocol under `runs/`. Only `run` launches numerical work; the retained process and clock implementation requires Windows.

The two files under [reproduce/protocols/](reproduce/protocols/) are benchmark input inventories. New runs use freshly prepared public protocols. Installed numerical runtimes, solver licenses, and full raw execution archives are external. [Training](training/README.md) gives the original training corpora, checksums, splits, scalers, warm checkpoints, and concrete retraining commands.

Legacy `DLA-CCG`, `CNAS`, `final`, and `dla_ccg_*` identifiers remain in versioned implementation paths and recorded data. They preserve imports, model compatibility, and observation identities; the public method name is LG-CCG.

```sh
python -m reproduce export --output dist/code_companion
```

Export validates selected code, data, and evidence and requires a fresh destination. See [Contributing](docs/CONTRIBUTING.md) and [Repository tracking](docs/REPOSITORY_TRACKING.md) before changing registered artifacts.

Original code uses the [MIT License](LICENSE). [Third-party notices](THIRD_PARTY_NOTICES.md) describe upstream material and dependencies. See [Citation](CITATION.md) when using the work.
