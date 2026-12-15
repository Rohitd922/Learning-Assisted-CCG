# Training and artifact materialization

The repository includes pretrained inference models and their benchmark inputs. The retained training scripts and compact run metadata explain how those models were generated. Exact retraining also requires the external training/label corpora, split records, and warm checkpoints referenced by the original scripts and configurations. Those assets are not supplied here; training and native optimization require the separately configured numerical environment and solver license.

## Knapsack

The retained stages are:

| Stage | Original script |
|---|---|
| Shared V9 MSE warm model | [train_joint_shared_mse_v9.py](../experiment_knapsack/scripts/second_stage_deepset/train_joint_shared_mse_v9.py) |
| Exact-ID ranking implementation | [train_v9_exact_id_shared_ranking.py](../experiment_knapsack/scripts/second_stage_deepset/train_v9_exact_id_shared_ranking.py) |
| Corrected warm-split ranking wrapper | [train_v9_warmsplit_exact_id_shared_ranking.py](../experiment_knapsack/scripts/second_stage_deepset/train_v9_warmsplit_exact_id_shared_ranking.py) |
| Solver artifact export | [materialize_v15p1_solver_artifacts.py](../experiment_knapsack/scripts/second_stage_deepset/materialize_v15p1_solver_artifacts.py) |

The wrapper uses the V9 warm model's ordered training/validation membership. Materialization converts the selected shared ranking model into the retained size-specific solver artifacts. Supporting trainer modules remain at their original import paths.

Compact records for the source ranking run are under [knapsack_v9_warmsplit_exact_id_shared_ranking_20260831](../experiment_knapsack/artifacts/second_stage_deepset/deepset_v9_exact_id_shared_ranking/knapsack_v9_warmsplit_exact_id_shared_ranking_20260831/): `summary.json`, `internal_promotion_gate.json`, and `shared/scaleaware_rank/{config.json,metrics.json,status.json}`. These describe the saved run; they do not replace its external training corpus, warm checkpoints, resume state, or full training history.

## Capital budgeting

| Stage | Original script |
|---|---|
| Label-data generation | [02_generate_training_data.py](../experiment_capital_budgeting/scripts/02_generate_training_data.py) |
| Resumable generation wrapper | [02c_generate_training_data_resumable.py](../experiment_capital_budgeting/scripts/02c_generate_training_data_resumable.py) |
| Base DeepSet training | [03_train_deepset.py](../experiment_capital_budgeting/scripts/03_train_deepset.py) |
| V18 scale-aware ranking fine-tuning | [03c_train_v18_scaleaware_ranking.py](../experiment_capital_budgeting/scripts/03c_train_v18_scaleaware_ranking.py) |

The [retained V18 model directory](../experiment_capital_budgeting/artifacts/deepset/capital_v18_scaleaware_rank_20260918/) includes `config.json`, `metrics.json`, and `training_history.json` alongside its inference artifacts. Fine-tuning additionally needs its exact generated training data and warm-start checkpoint. Label generation invokes optimization and requires a working licensed solver.

## Use and limits

Read the source and run configurations before starting a new training job. Their versioned paths, absolute provenance paths, dataset identities, split hashes, and model identifiers are preserved unchanged. For a new host or dataset, create a fresh protocol and output directory; do not overwrite registered checkpoints or results. The public method name is LG-CCG, while historical implementation labels remain for compatibility.

See [Reproducibility](../docs/REPRODUCIBILITY.md) for environment setup and solver-free verification. The supplied evidence supports the documented computational checks; this package does not by itself recreate external corpora, every historical training run, or every runtime claim. No training, model inference, or optimization is performed when copying or inspecting these files.
