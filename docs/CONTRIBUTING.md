# Contributing to Learning Assisted CCG

Use the current knapsack and capital-budgeting entrypoints listed in the [README](../README.md). Public documentation names the method LG-CCG; versioned implementation paths and legacy data-schema names remain for import and model compatibility.

Preserve registered inputs, models, observations, native statuses, and measured algorithm times. Develop a changed numerical method as a new version with a fresh protocol and output directory. Keep retained numerical source bytes intact when changing public terminology.

## Local checks

From the repository root, using only the Python standard library:

```sh
python -B -m reproduce verify --assets
python -B -m reproduce report-incumbents --check
python -B analysis/reproduce_claims.py --check
python -B analysis/check_cb_master_evidence.py --check
python -B examples/summarize_results.py
python -B -m unittest discover -s reproduce -t . -q
python -B -m training.assets verify
python -B -m training.verify_capital_optimizer --check
python -B -m unittest discover -s training -t . -q
python -B scripts/update_tracking.py --check
python -B scripts/check_links.py
```

The tests cover reporting/export, public KS numerical contracts, fresh native-protocol bindings, and the released evidence. Observation-identity checks preserve the reviewed 504 KS and 250 CB objective/time CSVs byte for byte. The [verification workflow](../.github/workflows/verify.yml) runs these checks without installing numerical packages or launching training, model inference, or optimization.

## Changes for review

Register new inputs, models, or proof dependencies in the catalog/export selection with hashes and provenance. Git tracks ordinary source contributions independently of the catalog. After changing ignore templates, run `python scripts/update_tracking.py` and review the generated policies.

Before committing:

```sh
python scripts/check_repo_readiness.py
git diff --check
```

After staging selected changes, run `python scripts/check_repo_readiness.py --staged` and `git diff --cached --check`. Update analysis and tests when reporting changes, and preserve the original observations.

New numerical cases use `python -m reproduce.native prepare`, `validate`, and `run` as described in [Reproducibility](REPRODUCIBILITY.md). Preparation and validation do not optimize; `run` does. Use fresh `runs/` destinations and a configured Windows Python/Julia/Gurobi environment. Solver licenses and installed runtimes require separate setup. Original training data access and historical retraining limits are documented in [Training](../training/README.md).
