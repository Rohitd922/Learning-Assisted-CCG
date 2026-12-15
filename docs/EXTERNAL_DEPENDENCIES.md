# External dependencies

LG-CCG uses Neur2RO as an upstream benchmark reference:

| Upstream | Pinned commit | Optional checkout path |
|---|---|---|
| [Neur2RO](https://github.com/khalil-research/Neur2RO) | `88a0896fe0688285d916ccbe2ce5943ac97449da` | `experiment_capital_budgeting/reference/neur2ro_upstream` |

The included selected inputs, models, and evidence support the documented verification and analysis commands. Historical workflows that import the full reference implementation additionally need that upstream checkout. When its directory is absent, restore the pinned version from the repository root:

```sh
git clone https://github.com/khalil-research/Neur2RO.git experiment_capital_budgeting/reference/neur2ro_upstream
git -C experiment_capital_budgeting/reference/neur2ro_upstream checkout --detach 88a0896fe0688285d916ccbe2ce5943ac97449da
```

Preserve local patches before replacing an existing checkout. Keep upstream licenses and attributions with redistributed material.

[requirements.txt](../requirements.txt) records numerical Python versions. Julia dependencies are frozen in `Project.toml` and `Manifest.toml`, recorded with Julia 1.12.4. Native protocols select Gurobi 13.0.3 and bind the original Windows interpreter/runtime files. Fresh native execution requires a configured environment, a separately obtained solver license, and a new reviewed protocol for any changed host.

Training corpora and four registered historical audit traces remain external. The included benchmark inputs and pretrained checkpoints do not provide the complete training workflow by themselves. Consult the catalog and [Reproducibility](REPRODUCIBILITY.md) for each command's scope. Figure generation uses the numerical plotting environment and writes to ignored `outputs/figures/`.
