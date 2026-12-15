# Knapsack V15.1: warm-split exact-ID shared-ranking protocol

Status: prospectively frozen before the corrected V15.1 launch.

Date: 2026-08-31

## Correction and scope

V15.1 supersedes the aborted V15 launch. V15 sorted the 500 allocation rows by
logical instance before applying the split. The completed warm V9 model had
instead used `base.collect_csv_files`, whose deterministic order is the
normalized relative CSV path. Although both orderings yield the same 399/101
and per-size counts, their memberships differ: only 19 of 101 development
instances overlap. Thus 82 proposed V15 development instances had been seen by
the warm checkpoint and train-only scalers. V15 was stopped after two
ineligible MSE-control epochs, before any artifact could be promoted. Its root
is invalid and must never be resumed, evaluated, or used downstream.

V15.1 is V9-only neural training and internal development evaluation. It never
reads external/benchmark/504/solver/Stage0-alpha/Stage1-external results and
never invokes Julia, a solver, a worst-three pilot, or full 504.

## Frozen inputs and outputs

Canonical corpus:

`experiment_knapsack/data/training_neur2ro_joint_v9_20260830`

Warm shared `wider48` ReLU model:

`experiment_knapsack/artifacts/second_stage_deepset/deepset_joint_shared_v9/knapsack_neur2ro_joint_shared_v9_20260830/wider48`

Required identical all-size warm checkpoint SHA-256:

`8bdc0027dd8ef5766868d56a4dc30aff61c3e798aefa86df1283987867925655`

Required identical x/xi input-scaler SHA-256:

`5e9d35d666bfe41fb14449c1ff6de03b945b42d7a66071286a0557ddcf3ef35c`

New artifact root only:

`experiment_knapsack/artifacts/second_stage_deepset/deepset_v9_exact_id_shared_ranking/knapsack_v9_warmsplit_exact_id_shared_ranking_20260831`

New log root only:

`experiment_knapsack/logs/v9_warmsplit_exact_id_shared_ranking_20260831`

The aborted V15 root is preserved as negative provenance and is not an input.

## Exact split and identity contract

1. Read exactly the four allocation manifests and 500 declared generator CSVs.
2. Normalize each relative path to `/`, sort lexicographically by that path,
   and assert this order is exactly the order returned by the original warm
   trainer's `base.collect_csv_files` for all seven sizes.
3. Apply `base.grouped_stratified_split` with fraction 0.8 and seed 20260830 to
   this path-ordered 500-instance list.
4. Freeze the sorted training-membership SHA-256 as
   `e26046082fb420d98af38628b3ad48ab30058ad1f2f14cc682a835b24242bdf1`
   and development-membership SHA-256 as
   `76af15bcbd4c9ef376da85f73fda48d824c8618cab66235503509d017616ef26`.
   The run fails closed if either changes.
5. Require 399 training and 101 development instances. Per-size counts for
   sizes 20 through 80 are respectively `(63,62,56,62,55,49,52)` and
   `(16,16,14,16,14,12,13)`.
6. Training group identity is exactly
   `(logical_instance, seed, decision_id)`. Row identity appends
   `scenario_id`. Every group contains scenario IDs 1 through 50 exactly once,
   its first-stage feature matrix is constant, and no row identity repeats.
7. Require 5,000 exact groups and 250,000 rows: train 3,990/199,500 and
   development 1,010/50,500, with zero membership overlap.
8. The historical rounded-x SHA-1 identity is audit-only and never used for
   training. Its fixed audit is 4,973 legacy groups, 25 collision clusters, 52
   collided exact groups, and group reduction 27.
9. Use only the frozen warm input and per-size output scalers. No scaler is fit
   on development.

The 101 instances are an internal development set already used by the warm
training run; this is adaptive development, not a fresh confirmatory test.

## Shared model, ablations, and loss

One shared ReLU `wider48` model serves sizes 20 through 80. Both ablations
restart from the same warm checkpoint and see each exact 50-row training group
once per epoch, without merging, replacement, downsampling, oversampling, or
hard-negative refresh. Each 400-row batch has eight complete groups and rotates
across sizes.

- `mse_control`: equal-present-size MSE only.
- `scaleaware_rank`: the same MSE anchor plus within-group standardized
  prediction ranking. Pairwise and expected-regret terms have coefficients
  0.075 and 0.175 and are detached-scale matched to the MSE anchor.

## Frozen optimization and epoch selection

- 30 maximum epochs; early-stop patience 10;
- AdamW learning rate `1e-5`, weight decay `5e-5`;
- gradient clip 1.0;
- ReduceLROnPlateau factor 0.5, patience 3, minimum LR `1e-7`;
- deterministic seed 20260830;
- aggregate and every-size scaled/original MSE cap: 1.15 times epoch-zero warm;
- scale-aware Recall@5 floor: warm minus 0.01;
- epoch zero is always the safe fallback.

MSE control selects eligible epochs lexicographically by scaled MSE, original
MSE, then regret. Scale-aware ranking selects by normalized top-1 adversarial
regret, negative Recall@5, scaled MSE, then original MSE. Earlier epoch wins a
tie.

## Frozen internal promotion gate

Only `scaleaware_rank` can be internally promoted. It must select a post-zero
epoch, pass every MSE cap, improve regret by at least 1% versus warm, be no
worse in regret than MSE control, and keep Recall@5 within 0.01 of both warm
and control. Failure means no promoted model. In either case external
evaluation and all solver work remain unauthorized.

## Resume, minimal artifacts, and launch

The run manifest binds this wrapper/trainer hash, this protocol hash, all 500
source hashes, allocation hashes, exact memberships, warm hashes, grouping
audit, hyperparameters, and new output root. Atomic epoch checkpoints contain
model/optimizer/scheduler, best state, histories, stop state, and RNG state.
Resume loads the checkpoint on the selected device but explicitly moves CPU
and CUDA RNG byte tensors back to CPU before restoring them.

Each ablation writes one shared PTH, config, metrics, common input scalers, and
seven output scalers. Per-size PTH/ONNX packaging and parity are deliberately
deferred to a separate post-training protocol. No evaluator or solver is
chained.

The launcher must pass Python compilation, synthetic exact-loss/sampler tests,
canonical metadata/warm-hash preflight, pinned wrapper/protocol hashes, and a
duplicate-process check before starting in the background.
