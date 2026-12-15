# Knapsack V15: V9-only exact-ID shared-ranking protocol

Status: prospectively frozen before V15 training, internal V9 validation, or any
downstream evaluation.

Date: 2026-08-31

## Purpose and scope

V15 asks one narrow question: does ranking-aligned fine-tuning improve the
selection quality of the existing shared V9 `wider48` ReLU DeepSet when the
training groups are the generator's explicit decision identities rather than a
rounded-feature hash?

This run is training plus internal development evaluation only. It does not
read benchmark/504, Neur2RO result, solver, Stage0-alpha, or Stage1 external
evaluation outputs. It does not invoke Julia, a mathematical-programming
solver, a worst-three pilot, or the full 504 panel. Its results cannot by
themselves authorize any solver run.

## Audit finding that motivates V15

The canonical V9 MSE trainer did use the canonical V9 corpus:

- `train_joint_shared_mse_v9.py`, SHA-256
  `1caf69801bd6b048f868daa15c032bea35b3c3c7d8346316e1ce70f6bff7c133`,
  loads `training_neur2ro_joint_v9_20260830` and trains one shared all-size
  MSE model. It does not need decision groups because it is MSE-only.
- `train_joint_hybrid_ranking_v10.py`, SHA-256
  `1c8de648273cd313af9cffc55984b49db94eeba9bcf61319160df4b199bfc092`,
  also includes canonical V9 rows, but obtains their ranking groups through
  `train_ranktail_ablation_v7p2.py`, SHA-256
  `f0c4bf493a6e36552018a1e7d7d6968254c5566b41701f88ea7f76ed5374c4cb`.
  That helper defines a decision group as instance identity plus SHA-1 of the
  first-stage feature matrix rounded to seven decimal places.
- Stage1, `train_v14_stage1_exact_dual_scaleaware.py`, SHA-256
  `6b850dd15da665e44f268be85a59966129e372a7b146b65ca823e99379f49ceb`,
  uses V9 explicit IDs correctly, but it is an immutable dual-domain screen and
  is not reused as this V9-only run.

The read-only corpus audit found 250,000 distinct explicit row identities and
5,000 exact decision groups. The historical rounded-x rule yields 4,973
groups: 25 collision clusters cover 52 distinct exact decisions, reducing the
group count by 27. Some resulting legacy groups have 100 or 150 rows. V15 must
recompute and assert these audit counts while also refusing to use the legacy
hash as a training identity.

## Immutable inputs

Canonical data root:

`experiment_knapsack/data/training_neur2ro_joint_v9_20260830`

Warm artifact root:

`experiment_knapsack/artifacts/second_stage_deepset/deepset_joint_shared_v9/knapsack_neur2ro_joint_shared_v9_20260830/wider48`

The warm model is the completed shared V9 `wider48` ReLU model. Across all
seven size artifacts, the checkpoint must be identical with SHA-256
`8bdc0027dd8ef5766868d56a4dc30aff61c3e798aefa86df1283987867925655`.
The x and xi input scaler files must each be identical across sizes with
SHA-256
`5e9d35d666bfe41fb14449c1ff6de03b945b42d7a66071286a0557ddcf3ef35c`.
Each size retains its own frozen output scaler; their hashes are recorded in
the V15 run manifest.

Reusable implementation parents are read-only:

- base DeepSet helper `py_training_deepset_all_sizes.py`, SHA-256
  `a77314c7c53239fd5da7e8e91ddb46382d1d97f4307e776e73b7246f169da469`;
- V12 grouped sampler/checkpointing reference
  `train_v10_tail_on_original_ranking_v12.py`, SHA-256
  `c2acaaa55797724936f7b760df5be84995b362070c55ad515a3abb4ba1d6eb86`;
- Stage1 exact-ID/scale-aware reference identified above.

V15 writes only to a new root:

`experiment_knapsack/artifacts/second_stage_deepset/deepset_v9_exact_id_shared_ranking/knapsack_v9_exact_id_shared_ranking_20260831`

Logs write only to:

`experiment_knapsack/logs/v9_exact_id_shared_ranking_20260831`

No old artifact or result root may be deleted, modified, or reused as output.

## Exact data and split contract

1. Exactly 500 generator CSV files and 500 allocation-manifest rows are
   required.
2. Every generator CSV has exactly 500 rows: 10 decisions by 50 scenarios.
3. Training identity is exactly
   `(logical_instance, seed, decision_id)`; row identity appends
   `scenario_id`. Rounded features, floating-point equality classes, target
   values, and corpus labels never define identity.
4. `logical_instance` is 1 through 500, `seed = logical_instance + 6`,
   `decision_id` is 1 through 10, and every decision contains each
   `scenario_id` 1 through 50 exactly once.
5. The first-stage feature matrix must be constant within every exact decision
   group, and no exact row identity may repeat.
6. The complete-instance split uses seed `20260830`, fraction 0.8, and the
   repository's grouped-stratified splitter on allocation metadata only. It
   must produce 399 training instances / 3,990 groups / 199,500 rows and 101
   development instances / 1,010 groups / 50,500 rows, with zero instance,
   group, or row overlap.
7. The expected per-size instance counts are train
   `(63,62,56,62,55,49,52)` and development
   `(16,16,14,16,14,12,13)` for sizes 20 through 80.
8. Frozen warm input and per-size output scalers are used. No scaler is fit on
   the 101 development instances.

The 101-instance partition is an internal development set already used to
select the warm V9 model. V15 is therefore adaptive model development, not a
fresh confirmatory paper test.

## Model and paired ablations

There is one shared model for sizes 20, 30, 40, 50, 60, 70, and 80. Both
ablations start from the exact same frozen `wider48` ReLU checkpoint, use the
same complete groups in the same deterministic epoch order, and preserve the
existing architecture and MILP-compatible ReLU semantics.

The paired ablations are:

1. `mse_control`: equal-present-size MSE only.
2. `scaleaware_rank`: the same MSE anchor plus scale-aware pairwise ranking and
   softmax expected-regret terms. Within each exact 50-row group, predictions
   are centered and divided by their root-mean-square scale before ranking.
   Pairwise and expected-regret raw losses are detached-scale matched to the
   current MSE anchor. Coefficients are respectively 0.075 and 0.175.

Every exact group is emitted once per epoch with no replacement, no
downsampling, no oversampling, and no hard-negative refresh. Batches contain
eight complete groups (400 rows) and are rotated across item sizes. Loss terms
are equal-weighted over item sizes present in the batch, rather than weighted
by raw row abundance.

## Frozen optimization

- maximum epochs: 30;
- early-stop patience: 10;
- AdamW learning rate: `1e-5`;
- weight decay: `5e-5`;
- gradient-norm clip: 1.0;
- LR scheduler: factor 0.5, patience 3, minimum LR `1e-7`;
- shared deterministic seed: `20260830`;
- MSE cap ratio: 1.15 relative to epoch-zero warm validation;
- Recall@5 floor for rank-epoch selection: warm Recall@5 minus 0.01.

The MSE cap applies to aggregate scaled MSE, aggregate original-unit MSE, and
both measures independently for every one of the seven sizes. Epoch zero is
always retained as the safe fallback.

`mse_control` chooses the eligible epoch by scaled MSE, then original MSE,
then normalized top-1 adversarial regret. `scaleaware_rank` chooses among
MSE-cap-eligible, recall-floor-eligible epochs by normalized top-1 adversarial
regret, then negative Recall@5, then scaled MSE, then original MSE. Ties use the
earlier epoch.

## Frozen internal promotion gate

Both ablations and epoch zero are reported regardless of outcome. Only
`scaleaware_rank` can be named the V15 promoted candidate, and only when all of
the following hold on the 101-instance V9 development split:

- selected epoch is later than epoch zero;
- all aggregate and per-size scaled/original MSE ratios versus warm are at most
  1.15;
- normalized top-1 adversarial regret is at most 0.99 times warm regret;
- normalized top-1 adversarial regret is no worse than `mse_control`;
- Recall@5 is no more than 0.01 below warm and no more than 0.01 below
  `mse_control`.

Failure means no promoted V15 candidate. It must not be reinterpreted after
seeing metrics, and it never triggers external evaluation or a solver.

## Resume, provenance, and materialization

The run manifest binds the trainer and protocol hashes; all 500 source file
paths, sizes, logical IDs, byte sizes, and SHA-256 hashes; allocation manifests;
warm checkpoint/config/scaler hashes; split membership hashes; exact grouping
audit; hyperparameters; loss definitions; and output root. Resume refuses a
changed contract.

Epoch checkpoints are atomically replaced and include current/best model,
optimizer, scheduler, histories, best epoch, stop state, and Python/NumPy/Torch
CPU/CUDA RNG states. Completed artifacts are validated before skipping.

Each ablation materializes one shared PTH state and standard per-size PTH/ONNX,
config, metrics, and scaler directories under the new root. Per-size PTH files
must be byte-identical copies of the shared selected state. Materialization is
for future offline evaluation only; no evaluation is part of this launcher.

## Launch boundary

The launcher may run only after Python compilation, the trainer's synthetic
self-test, protocol/trainer hash checks, canonical metadata preflight, warm
artifact hash checks, and a no-duplicate-process check succeed. It launches
training in the background and records PID/stdout/stderr. It never chains an
evaluator, Julia, a solver, or a 504 run.
