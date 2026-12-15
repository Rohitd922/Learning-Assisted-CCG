# Capital-budgeting master evidence

These compact tables project numeric and identity fields from the **original saved runs**, selected by the terminal manifest with SHA-256 `28db9100de202b0af75655c2b479d1341f05a2737a505be7ff5e5d012cf084f3`. No training, model inference, optimization, imputation, or replacement timing was performed.

- [cases.csv](cases.csv) has exactly 250 unique cases: 50 seeds at each of 10, 20, 30, 40, and 50 projects. It binds the selected decisions, original charged times, final pool and active sizes, per-case master counts, and source record hashes.
- [master_solves.csv](master_solves.csv) has one row per original application master optimization: 852 rows, including 18 accuracy-refinement solves. `solve_index` is the 1-based position in that case's saved `result.original_optimize_log`; it is distinct from an outer iteration or accepted round.
- [provenance.json](provenance.json) records extraction rules, checksums, coverage, maxima, and the exact aggregation results.

The 24 cases completed in the original primary cohort and the 226 continuation cases form one complete selection. Each selected case has one recorded charged attempt and no prior operational attempt. The two selected attempt trees contain exactly those 250 attempts, with no additional interrupted or retry attempts. Counts exclude unrelated pilots, calibration, posthoc recourse evaluations, and auxiliary selectors. Accuracy refinements are separate master calls and are included; they are not additional benchmark cases or retried application runs.

| Quantity | Verified value | Location attaining maximum |
|---|---:|---|
| Mean final pool size \(\lvert P\rvert\) | 5.484 | — |
| Maximum final pool size | 11 | `n10_seed38`, terminal pool; its final active set has 9 scenarios, represented at solve 7 / model version 7 |
| Mean final active size \(\lvert A\rvert\) | 5.472 | — |
| Maximum final active size | 10 | `n10_seed4` and `n10_seed42` |
| Maximum active size across master solves | 10 | `n10_seed4`, solve 8 / model 8; `n10_seed42`, solve 6 / model 6 |
| Total master solves | 852 | 834 initial-accuracy solves plus 18 accuracy refinements |
| Largest logged master before presolve | 401 variables | `n50_seed26`, solve 4 / model 4, with 7 active scenarios |

Final pool identities come from `result.final_pool_ids`; final active identities come from `result.final_active_ids`. They are not interchangeable. At termination, `n10_seed38` has 11 pool scenarios and 9 active scenarios; `n20_seed18` has 10 and 9. In the remaining 248 cases the two sizes agree. The final pool may include scenarios certified without installing them in a master.

## Observed and reconstructed dimensions

The retained [runtime adapter](../../experiment_capital_budgeting/src/capital_budgeting/runtime_solver_20261205_v5.py), `CalibratedCapitalAdapter.solve`, is byte-identical to the implementation bound by the original records. Its SHA-256 is `a6b96b86ab8cf9e5c8489ff3f89d02f4968792b01e295687f6d2ec9aeb80398b`.

`logged_variables` projects `original_optimize_log[*].variables`, written from `int(model.NumVars)` after model construction and update, before `model.optimize`. `logged_variables_after` projects `explicit_variables_after`, written from `int(model.NumVars)` after optimization. These are logged solver model counts. `recorded_expected_variables_before` projects the implementation's computed `expected_vars`; despite its historical field name, it is not an independent solver measurement. `reconstructed_variables` is computed separately from \(n+1+n\lvert A\rvert\), using the recorded active identities. All four values agree in every one of the 852 saved master solves, with zero discrepancies. The 401-variable maximum is therefore supported by the logs as well as by the formula; it is not inferred from the illustrative 50-project/seven-scenario example alone.

## Deterministic verification

From the repository root, Python 3.11+ and its standard library suffice:

```sh
python -B analysis/check_cb_master_evidence.py --check
python -B -m unittest reproduce.test_cb_runtime -q
```

The check requires complete unique case and solve coverage, validates dimensions and refinement counting, matches all 250 decision IDs and full-precision original algorithm times to the unchanged comparison CSV, hashes all 250 public benchmark inputs, and checks the runtime summary and evidence checksums. The nine focused tests also reject missing or duplicate cases/solves, changed observations, dropped refinement counts, and independently corrupted dimension fields.

The original full native records total 2,024,974,256 bytes. They and the original terminal manifest are not distributed in this compact release. A public checkout independently checks the distributed extracts and their aggregates; it cannot independently inspect those unreleased original records. Given an original archive, the same script can re-extract every field and require byte-identical CSVs without changing it:

```sh
python -B analysis/check_cb_master_evidence.py --source-workspace ORIGINAL_ARCHIVE_ROOT --terminal-manifest ORIGINAL_TERMINAL_MANIFEST --check
```

Use `--output FRESH_DIRECTORY` in place of `--check` to write a separate extraction into a new directory. The extraction verifies the terminal manifest checksum and all its selected native, canonical, completion, and benchmark-input bindings. It checks the attempt inventory, exact final active/pool identities, decision hashes, and charged-time agreement. Paths in the original bindings are resolved relative to the supplied original archive root; they are not required by the default public check.
