# Training data, models, and retraining

The public release separates **benchmark inputs** (504 KS and 250 CB cases) from **generated training data** (500 instances and 250,000 recourse-label rows per application). Original numerical assets are distributed unchanged. The [asset inventory](assets.json) records their sizes, SHA-256 hashes, corpus counts, and split provenance. The KS corpus is a separate public release download; the CB corpus, original warm checkpoints, scalers, and inference models are included in Git.

## Verify and obtain the original data

From the repository root, Python 3.11+ and its standard library can verify all included training assets and both split inventories:

```sh
python -m training.assets verify
```

For KS, download the [original 500-instance corpus](https://github.com/Rohitd922/Learning-Assisted-CCG/releases/download/training-data-v1/knapsack_v9_training_data.zip) and extract it with the verifier. The following command downloads only if the archive is absent and requires a fresh extraction destination:

```sh
python -m training.assets prepare-ks --download --archive runs/training_assets/knapsack_v9_training_data.zip --output runs/ks_training/data
```

To use a manually downloaded archive, give its path with `--archive` and omit `--download`. The archive is 146,984,493 bytes; SHA-256 is `54578ae5dc912f91be1e8bf87ab19c012838754ea2a7f0a5cca64c711321f70d`. It contains 500 original labeled CSVs and four original allocation CSVs. Extraction checks the exact member set, file sizes, and every file digest. It does not need private paths, cached data, credentials, or numerical packages. It requires approximately 1.7 GB of free disk space. Regenerated binary caches are unnecessary and are not distributed.

For CB, the [original data directory](../experiment_capital_budgeting/data/training/run_2026-08-22_03-11-36_tag_paper_distribution_exact_total_objective_v002/) contains `manifest.json` and `size_10.npz` through `size_50.npz`. Its original manifest SHA-256 is `1363bc15d764799ccc3f93cce5096459946875cfd935105714eacd109fb76b6b`. Each NPZ contains 100 instances and 50,000 feasible objective labels, including the original coefficients, decisions, uncertainty samples, instance identities and negative-total-revenue labels. This gives 500 instances, ten first-stage decisions per instance and 50 scenarios per decision: 250,000 labels in total. All retained labels were recorded as optimal in the generation manifest.

After installing NumPy, `python -m training.verify_data --ks-data runs/ks_training/data` checks all original KS row identities, counts and digests, all CB NPZ labels and counts, and the reconstructed CB split. Omitting `--ks-data` checks the included CB corpus without downloading KS data. This launches no optimization, inference, or training.

## Splits, scalers, and checkpoints

| Application | Training | Validation | Test | Record |
|---|---:|---:|---:|---|
| KS instances / rows | 399 / 199,500 | 101 / 50,500 | No separate test split | [Original membership and corpus hashes](evidence/knapsack_split_membership.csv) |
| CB instances / rows | 400 / 200,000 | 50 / 25,000 | 50 / 25,000 | [Membership reconstructed from recorded seed](evidence/capital_split_membership.csv) |

The KS membership comes from the saved ranking run contract and preserves complete-instance separation; the warm and ranking stages use the same 399/101 membership. CB membership is a deterministic reconstruction using the retained base trainer's per-size group ordering and NumPy 2.0.1 `default_rng(74001)`; it is **not a recovered original split file**. The training and held-out instances are separate from the published evaluation benchmarks.

KS warm checkpoints, per-size label scalers, common feature scalers, configurations and `run_summary.json` are supplied under [the original wider48 warm directory](../experiment_knapsack/artifacts/second_stage_deepset/deepset_joint_shared_v9/knapsack_neur2ro_joint_shared_v9_20260830/wider48/). The seven warm checkpoints share SHA-256 `8bdc0027dd8ef5766868d56a4dc30aff61c3e798aefa86df1283987867925655`. The [selected shared ranking checkpoint](../experiment_knapsack/artifacts/second_stage_deepset/deepset_v9_exact_id_shared_ranking/knapsack_v9_warmsplit_exact_id_shared_ranking_20260831/shared/scaleaware_rank/best_model.pth) has SHA-256 `1c87f5edba20d8c7d5e057cb6cb2103644cdc6ddf7e89ec91b07f23845629af1`; its seven solver-ready packages are retained separately with scalers and ONNX specifications.

CB's [original MSE warm directory](../experiment_capital_budgeting/artifacts/deepset/exp_2026-08-22_05-12-53_tag_capital_budgeting_total_objective_milpsafe_v002/) contains the model with SHA-256 `474fec57c8405632fd2fa32c38f5719d8775b0df9c4238e35c1924686ea84c58`, architecture, scalers, acceptance and saved training metadata. The [selected ranking directory](../experiment_capital_budgeting/artifacts/deepset/capital_v18_scaleaware_rank_20260918/) includes its epoch-17 inference model, scalers, configuration and 22-epoch training history. Historical source-bound evidence establishes Adam with zero weight decay for ranking; historical MSE optimizer settings remain unresolved. The current MSE script uses Adam with zero weight decay, which alone does not establish what ran originally. The [optimizer evidence](evidence/README.md) separates these historical findings from current-source behavior.

## Inference and optimization

Install the [documented numerical environment](../docs/REPRODUCIBILITY.md). Pretrained-model inference needs no training corpus and creates no mathematical program:

```sh
python -m training.inference ks
python -m training.inference cb
```

These demonstrations use the first supplied benchmark input with a fixed all-zero first-stage decision and all-zero scenario. KS reports predicted total cost; CB reports predicted adverse loss and its negated revenue. The predictions are estimates, not certified objectives. CB's existing formulation import requires the `gurobipy` package, but these commands create no solver model and need no Gurobi license. The helper uses the original neural interfaces, feature order, scalers, and deployed model weights.

Fresh native optimization additionally needs licensed Gurobi; KS also needs Julia and its Python bridge. Follow the concrete `python -m reproduce.native prepare`, `validate`, and `run` examples in [Reproducibility](../docs/REPRODUCIBILITY.md). The current process runner requires Windows. These commands create new runs and do not reproduce original elapsed times exactly.

## Retrain on the released original data

The commands below **start new training** and were not executed during release verification. Use a fresh output root for every job. Never overwrite registered models or observations. Numerical dependencies and a compatible PyTorch runtime are required; a solver is needed for generating new labels, not for training on supplied labels.

For KS MSE pretraining on the extracted corpus, use the retained [shared warm trainer](../experiment_knapsack/scripts/second_stage_deepset/train_joint_shared_mse_v9.py):

```sh
python experiment_knapsack/scripts/second_stage_deepset/train_joint_shared_mse_v9.py --data-root runs/ks_training/data --output-root runs/ks_training/mse --architectures wider48 --sizes 20,30,40,50,60,70,80 --epochs 180 --patience 18 --batch-size 512 --learning-rate 0.0007 --weight-decay 0.00001 --seed 20260830
```

For the ranking stage, use the **released original warm model**, whose byte identity the historical trainer checks, and a [fresh public protocol](protocols/knapsack_ranking.json):

```sh
python experiment_knapsack/scripts/second_stage_deepset/train_v9_warmsplit_exact_id_shared_ranking.py --data-root runs/ks_training/data --warm-root experiment_knapsack/artifacts/second_stage_deepset/deepset_joint_shared_v9/knapsack_neur2ro_joint_shared_v9_20260830/wider48 --protocol training/protocols/knapsack_ranking.json --output-root runs/ks_training/ranking --device cuda
```

Add `--metadata-preflight-only` to verify the corpus identities, ordered split membership and warm assets without fitting a model. `--device cpu` is available for new training, but does not recreate the historical GPU environment. The public protocol replaces the private planning document only as the fresh run's recorded protocol bytes; it is not a replay of the historical protocol. Ranking hyperparameters remain in the preserved source: AdamW, learning rate `1e-5`, weight decay `5e-5`, batch size 400 rows (eight complete 50-scenario decision groups), maximum 30 epochs, and patience ten. The preserved command trains both its historical MSE control and scale-aware ranking variants; it has no CLI switch to select only the latter. A newly trained warm model can differ in bytes and is deliberately rejected by this historical fine-tuner's checkpoint-identity check. The supplied [materialization script](../experiment_knapsack/scripts/second_stage_deepset/materialize_v15p1_solver_artifacts.py) is bound to the original selected ranking checkpoint; it does not automatically deploy arbitrary newly trained models.

For CB MSE pretraining, use the original included corpus explicitly:

```sh
python experiment_capital_budgeting/scripts/03_train_deepset.py --data-run experiment_capital_budgeting/data/training/run_2026-08-22_03-11-36_tag_paper_distribution_exact_total_objective_v002 --output-root runs/cb_training/mse --tag public_reproduction --epochs 500 --batch-size 1024 --learning-rate 0.001 --patience 50 --restarts 3 --seed 74001
```

For CB ranking, first make a fresh copy of the supplied original warm artifact whose `data_run` points to the corpus on the reader's host. The original historical configuration stays untouched. This preparation uses only the standard library and launches no training:

```sh
python -m training.assets prepare-cb-warm --output runs/cb_training/warm
python experiment_capital_budgeting/scripts/03c_train_v18_scaleaware_ranking.py --warm-artifact-dir runs/cb_training/warm --output-dir runs/cb_training/ranking --epochs 22 --group-batch-size 32 --learning-rate 0.0007 --seed 74001
```

The preserved ranking implementation uses Adam, with zero weight decay. Do not substitute AdamW when reproducing that implementation. The prepared warm copy changes only its host-local `data_run` configuration value. This stage uses the original warm weights and scalers rather than treating a newly retrained warm model as byte-identical to the historical one.

## Generate new labels and limits of exact regeneration

Both original corpora can be recovered **byte for byte from the distributed files**. Fresh generation runs optimization and is not needed for table reproduction, inference, or retraining on these labels. Exact regenerated file bytes and bit-identical model weights are not guaranteed: historical environments, solver choices and numerical libraries affect outputs, complete training resume/optimizer/RNG states are not distributed, and CB MSE lacks a recovered source-at-launch record.

The retained KS [joint-data generator](../experiment_knapsack/src/training_data_generator_neur2ro_joint_v9.jl) and its [instance generator](../experiment_knapsack/src/instance_generator.jl) preserve the original generation algorithm. It uses seed `logical_instance + 6`, ten decisions and 50 scenarios per decision. Its `V9_DATA_ROOT`, `V9_LOWER_INSTANCE`, `V9_UPPER_INSTANCE`, `V9_SHARD_TAG`, and `V9_RESUME` environment variables control a fresh output; never point them to the distributed data. Julia/solver requirements are described in [Reproducibility](../docs/REPRODUCIBILITY.md).

The CB [generator](../experiment_capital_budgeting/scripts/02_generate_training_data.py) and [resumable wrapper](../experiment_capital_budgeting/scripts/02c_generate_training_data_resumable.py) preserve the original sampling and exact binary recourse. For an independently generated corpus of the recorded size, use `--sizes 10,20,30,40,50 --instances 100 --x-per-instance 10 --xi-per-x 50 --seed 73001 --recourse-time-limit 60 --output-root runs/cb_labels --tag public_generation` with the resumable wrapper. The non-resumable generator's default `--instances 500` is **per size**, so its defaults do not reproduce the paper's 500-instance total. Generated optimization results must be independently validated; no such jobs were run in preparing this release.

Historical labels and paths are retained for compatibility; the public method name is LG-CCG. This release supplies original corpora and essential warm/inference artifacts, but does not promise recovery of every historical execution state or exact host-dependent training/optimization time. No access-on-request claim is made.
