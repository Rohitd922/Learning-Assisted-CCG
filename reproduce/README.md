# Computational artifact catalog

From the repository root, Python 3.11+ can run these standard-library commands:

```sh
python -m reproduce list
python -m reproduce verify --assets
python -m reproduce report-incumbents --check
python analysis/reproduce_claims.py --check
python analysis/check_cb_master_evidence.py --check
python -m unittest discover -s reproduce -t . -q
python -m reproduce export --output dist/code_companion
```

The catalog covers the published 504-case KS and 250-case CB comparisons. The JSON files under `protocols/` are benchmark input inventories with method settings. They do not launch numerical work.

Each `manifest.json` file entry records a relative path, SHA-256, byte size, roles, study memberships, and inclusion flag. Included artifacts comprise the required public numerical sources, benchmark inputs, pretrained and warm-start weights, CB training data, split inventories, scalers, and compact evidence. The original KS training corpus is a separate public release download with archive and member checksums in [Training](../training/README.md). Interpreter/solver installations, licenses, optimizer/RNG resume states, and complete raw execution archives are not supplied.

`verify --assets` checks distributed source, input, model, and evidence bindings. `report-incumbents --check` validates saved KS decisions and independently checked full-domain objective intervals, preserving original statuses and times and keeping added evaluation cost separate. Derived tables are under [results/](../results/); [analysis/reproduce_claims.py](../analysis/reproduce_claims.py) checks the supplied computational comparisons.

`python -m reproduce.native prepare` creates a fresh single-case protocol binding current source, input, model, and local executable hashes. `validate` checks it and prints the command; `run` launches optimization. The CLI accepts KS/CB cases and uses fresh paths below `runs/`. See [Reproducibility](../docs/REPRODUCIBILITY.md) for exact commands and environment requirements. The retained native process implementation requires Windows.

The standard-library tests cover reporting/export, public KS numerical contracts, fresh native protocols, released evidence, and the unchanged 504 KS and 250 CB observation files. None runs optimization, training, or neural inference.

Export validates selected files before creating a fresh directory inside the checkout, preserves registered bytes, and includes code, analysis, documentation, and setup tools. Generated outputs, caches, installed runtimes, and unselected files are excluded. Existing destinations are preserved. Check exported trees with the same verification, analysis, and test commands.
