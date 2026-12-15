# Reproducibility

The repository supports reanalysis of the published KS 504-case and CB 250-case comparisons and fresh single-case native runs. Saved-result checks and numerical execution have different dependencies.

## Validate retained results

From the repository root, Python 3.11+ and its standard library can run:

```sh
python -m reproduce list
python -m reproduce verify --assets
python -m reproduce report-incumbents --check
python analysis/reproduce_claims.py --check
python examples/summarize_results.py
python -m unittest reproduce.test_reproduce reproduce.test_incumbents reproduce.test_knapsack_contracts reproduce.test_native -q
```

The 34 tests comprise 15 reporting/export tests, 14 public KS numerical-contract tests, and five native-protocol tests. They use synthetic adapter responses or temporary file fixtures and launch no numerical work. KS checks cover budget B, accuracy, handoff, original-model audit requirements, master-call caps, and the shared deadline. Protocol tests reject changed sources, inputs, models, settings, runtimes, and unsafe or reused output locations.

- [KS 504-case CSV](../results/incumbents_at_stop_20261213/all504_incumbents.csv): use `reported_*` fields for complete incumbent/objective/time reporting. Original acceptance flags, stopping statuses, and algorithm times are preserved.
- [CB 250-case CSV](../results/capital_budgeting_250_export_20261214/capital_budgeting_250_comparisons.csv): all three methods on every project-count/seed pair. Its [column definitions](../results/capital_budgeting_250_export_20261214/README.md) explain intervals and timing.

KS objectives are full-domain numerical intervals for saved feasible decisions; added fixed-decision evaluation cost is separate from algorithm time. CB objectives use a common finite scenario union, adaptive recourse, and original fractional budgets. They are not full-box optimality certificates. Reference runtimes retain their original environments and measurement boundaries.

## Numerical environment

The recorded numerical environment used CPython 3.11.14 on Windows. [requirements.txt](../requirements.txt) records numerical package versions. For a fresh environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Native KS execution additionally needs Julia 1.12.4 with the root `Project.toml`/`Manifest.toml` environment, the configured Julia/Python bridge, and licensed Gurobi 13.0.3. CB needs the numerical Python environment and licensed Gurobi. Installing `gurobipy` does not provide a license. The recorded PyTorch build was `2.9.1+cu128`; requirements specify its base version.

The public native launcher currently requires Windows because the retained process and deadline implementation uses Windows contracts. Package installation and executable hashes do not validate a solver license or the Julia/Python bridge; configure and check these before launching a case.

## Prepare, validate, and run one case

The two JSON files under [reproduce/protocols/](../reproduce/protocols/) list benchmark jobs, input paths/hashes, models, and method settings. They are inventories, not executable run protocols.

From PowerShell at the repository root, choose a KS input from its inventory. Replace the Julia executable path with the configured local executable:

```powershell
$ksInput = (Get-Content reproduce/protocols/knapsack_primary.json -Raw | ConvertFrom-Json).jobs[0].input_path
.venv\Scripts\python -m reproduce.native prepare ks --input $ksInput --protocol runs/ks_example/protocol.json --output runs/ks_example/native --julia "C:\path\to\julia.exe"
.venv\Scripts\python -m reproduce.native validate --protocol runs/ks_example/protocol.json
```

For CB, the first benchmark is directly addressable:

```powershell
.venv\Scripts\python -m reproduce.native prepare cb --input experiment_capital_budgeting/data/benchmarks/CB_n10_xi4_s1 --protocol runs/cb_example/protocol.json --output runs/cb_example/native
.venv\Scripts\python -m reproduce.native validate --protocol runs/cb_example/protocol.json
```

`prepare` records the current source/input/model hashes and selected local Python executable; KS also records Julia. The Python executable defaults to the one running the command, or can be supplied with `--python`. Protocol and output locations must be separate fresh paths below `runs/`. `validate` checks bindings and prints the numerical command without launching it.

The following commands **run optimization**. Execute only the case you intend to run after validating its environment:

```powershell
.venv\Scripts\python -m reproduce.native run --protocol runs/ks_example/protocol.json
.venv\Scripts\python -m reproduce.native run --protocol runs/cb_example/protocol.json
```

KS retains target 5/max 16 scenarios, five search rounds, budget B with eight total/three per-invocation master calls, one routine admission, and 600 online seconds. CB retains target 8/max 16 scenarios and 600 online seconds. Fresh runs produce new observations; they do not recreate original host timing or replay a private experiment campaign. Never overwrite published inputs, models, or result tables. Use another fresh run directory for a repeat.

## Figures, training, and export

With numerical plotting dependencies installed:

```sh
python analysis/figures/generate.py
```

The generator reads committed numerical data and writes to a fresh ignored `outputs/figures/` directory. Use `--output-dir` with another new destination for a repeat. Plotting launches no optimization.

Pretrained inference models are included. Exact retraining additionally requires the external corpora, split records, warm checkpoints, and generation setup described in [Training](../training/README.md). Complete raw execution archives and installed licensed runtimes are not distributed. Artifact checks do not recreate these external assets or promise every historical runtime on a new machine.

```sh
python -m reproduce export --output dist/code_companion
```

Export validates selected code/data and writes a checksum receipt to a fresh directory inside the checkout. Re-run asset, reporting, claim, and test commands from that directory. The [tracking policy](REPOSITORY_TRACKING.md) excludes generated and local files. Versioned source paths and legacy schema names remain for compatibility with the retained numerical implementation and observations.
