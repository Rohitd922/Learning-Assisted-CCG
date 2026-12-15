from __future__ import annotations

"""Corrected V15.1 wrapper for the V9 exact-ID shared-ranking trainer.

The parent trainer contains the training implementation.  This append-only
wrapper fixes two pre-training contract issues without modifying or resuming
the aborted V15 root:

* reproduce the warm V9 model's path-ordered 399/101 membership exactly;
* force serialized RNG byte tensors back to CPU during CUDA resume.
"""

from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

import train_v9_exact_id_shared_ranking as parent


SCRIPT_PATH = Path(__file__).resolve()
EXPERIMENT_ROOT = SCRIPT_PATH.parents[2]
EXPECTED_TRAIN_MEMBERSHIP_SHA256 = (
    "e26046082fb420d98af38628b3ad48ab30058ad1f2f14cc682a835b24242bdf1"
)
EXPECTED_VALIDATION_MEMBERSHIP_SHA256 = (
    "76af15bcbd4c9ef376da85f73fda48d824c8618cab66235503509d017616ef26"
)
PROTOCOL_PATH = (
    EXPERIMENT_ROOT
    / "KNAPSACK_V15P1_V9_WARM_SPLIT_EXACT_ID_RANKING_PROTOCOL_20260831.md"
)
OUTPUT_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_v9_exact_id_shared_ranking"
    / "knapsack_v9_warmsplit_exact_id_shared_ranking_20260831"
)


_metadata_preflight_parent = parent.metadata_preflight


def metadata_preflight_warm_path_order(data_root: Path) -> dict[str, Any]:
    metadata = _metadata_preflight_parent(data_root)
    records = sorted(metadata["records"], key=lambda row: str(row["relative_path"]))

    # Bind the corrected ordering to the exact ordering used by the warm
    # trainer, rather than merely assuming that lexicographic paths match.
    collected = [
        Path(path).resolve().relative_to(data_root.resolve()).as_posix()
        for path in parent.base.collect_csv_files(
            str(data_root.resolve()), None, list(parent.SIZES)
        )
    ]
    relative_paths = [str(row["relative_path"]) for row in records]
    if collected != relative_paths:
        raise RuntimeError(
            "Corrected path order differs from the warm trainer's collect_csv_files order"
        )

    names = [
        f"v9|logical_instance_{int(row['logical_instance']):04d}|seed_{int(row['seed'])}"
        for row in records
    ]
    sizes = [int(row["n_items"]) for row in records]
    train_positions_raw, validation_positions_raw = parent.base.grouped_stratified_split(
        sizes, names, 0.8, parent.SPLIT_SEED
    )
    train_positions = {
        int(value) for value in np.asarray(train_positions_raw, dtype=np.int64)
    }
    validation_positions = {
        int(value) for value in np.asarray(validation_positions_raw, dtype=np.int64)
    }
    train_members = sorted(names[index] for index in train_positions)
    validation_members = sorted(names[index] for index in validation_positions)
    train_hash = parent.json_hash(train_members)
    validation_hash = parent.json_hash(validation_members)
    if train_hash != EXPECTED_TRAIN_MEMBERSHIP_SHA256:
        raise RuntimeError(f"Warm training membership changed: {train_hash}")
    if validation_hash != EXPECTED_VALIDATION_MEMBERSHIP_SHA256:
        raise RuntimeError(f"Warm validation membership changed: {validation_hash}")
    if (
        len(train_positions) != 399
        or len(validation_positions) != 101
        or train_positions.intersection(validation_positions)
    ):
        raise RuntimeError("Corrected warm split is not disjoint 399/101")
    train_counts = tuple(
        Counter(sizes[index] for index in train_positions)[size]
        for size in parent.SIZES
    )
    validation_counts = tuple(
        Counter(sizes[index] for index in validation_positions)[size]
        for size in parent.SIZES
    )
    if (
        train_counts != parent.TRAIN_INSTANCE_COUNTS
        or validation_counts != parent.VALIDATION_INSTANCE_COUNTS
    ):
        raise RuntimeError("Corrected warm split per-size counts changed")
    for position, record in enumerate(records):
        record["instance_name"] = names[position]
        record["split"] = "train" if position in train_positions else "validation"
    metadata["records"] = records
    metadata["train_instances"] = train_members
    metadata["validation_instances"] = validation_members
    metadata["train_instance_counts_by_size"] = dict(
        zip(map(str, parent.SIZES), train_counts)
    )
    metadata["validation_instance_counts_by_size"] = dict(
        zip(map(str, parent.SIZES), validation_counts)
    )
    metadata["warm_split_contract"] = {
        "ordering": "normalized relative path, identical to warm collect_csv_files",
        "train_membership_sha256": train_hash,
        "validation_membership_sha256": validation_hash,
        "aborted_logical_order_split_used": False,
    }
    return metadata


def restore_rng_state_cpu_safe(state: Mapping[str, Any]) -> None:
    parent.random.setstate(state["python"])
    parent.np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].detach().cpu())
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(
            [value.detach().cpu() for value in state["torch_cuda"]]
        )


def main() -> int:
    # All lookups in parent.main are module-global at runtime.  Bind the
    # append-only corrected implementation and provenance before parsing args.
    parent.metadata_preflight = metadata_preflight_warm_path_order
    parent.restore_rng_state = restore_rng_state_cpu_safe
    parent.SCRIPT_PATH = SCRIPT_PATH
    parent.DEFAULT_PROTOCOL = PROTOCOL_PATH
    parent.DEFAULT_OUTPUT_ROOT = OUTPUT_ROOT
    return parent.main()


if __name__ == "__main__":
    raise SystemExit(main())
