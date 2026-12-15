# Computational artifact catalog

From the repository root, Python 3.11+ can run these standard-library commands:

```sh
python -m reproduce list
python -m reproduce verify --assets
python -m reproduce report-incumbents --check
python analysis/reproduce_claims.py --check
python -m unittest reproduce.test_reproduce reproduce.test_incumbents reproduce.test_knapsack_contracts reproduce.test_native -q
python -m reproduce export --output dist/code_companion
```

The catalog covers the published 504-case KS and 250-case CB comparisons. The JSON files under `protocols/` are benchmark input inventories with method settings. They do not launch numerical work.

Each `manifest.json` file entry records a relative path, SHA-256, byte size, roles, study memberships, and inclusion flag. Included artifacts comprise the required public numerical sources, benchmark inputs, pretrained models, and compact evidence. Interpreter/solver installations, licenses, full training corpora, and complete raw execution archives require separate setup or storage.

`verify --assets` checks distributed source, input, model, and evidence bindings. `report-incumbents --check` validates saved KS decisions and independently checked full-domain objective intervals, preserving original statuses and times and keeping added evaluation cost separate. Derived tables are under [results/](../results/); [analysis/reproduce_claims.py](../analysis/reproduce_claims.py) checks the supplied computational comparisons.

`python -m reproduce.native prepare` creates a fresh single-case protocol binding current source, input, model, and local executable hashes. `validate` checks it and prints the command; `run` launches optimization. The CLI accepts KS/CB cases and uses fresh paths below `runs/`. See [Reproducibility](../docs/REPRODUCIBILITY.md) for exact commands and environment requirements. The retained native process implementation requires Windows.

The 34 standard-library tests comprise 15 reporting/export, 14 public KS numerical-contract, and five native-protocol tests. None runs optimization or neural inference.

Export validates selected files before creating a fresh directory inside the checkout, preserves registered bytes, and includes code, analysis, documentation, and setup tools. Generated outputs, caches, installed runtimes, and unselected files are excluded. Existing destinations are preserved. Check exported trees with the same verification, analysis, and test commands.
