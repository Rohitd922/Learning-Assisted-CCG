"""Check released CB model lineage and selection records, without importing torch.

The execution-journal extraction is an attestation with a retained private digest.
This check does not reconstruct a missing optimizer state or certify that journal.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "training/evidence/capital_optimizer.json"
RANK_SCRIPT = "experiment_capital_budgeting/scripts/03c_train_v18_scaleaware_ranking.py"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _selection_key(source: str):
    tree = ast.parse(source)
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "selection_key")
    namespace = {"Any": Any}
    exec(compile(ast.Module(body=[function], type_ignores=[]), RANK_SCRIPT, "exec"), namespace)
    return namespace["selection_key"]


def verify(root: Path = ROOT, evidence: dict | None = None) -> dict:
    evidence = read_json(root / "training/evidence/capital_optimizer.json") if evidence is None else evidence
    _require(evidence["schema"] == "capital_optimizer_provenance_v1", "Unknown evidence schema")
    for relative, expected in evidence["source_sha256"].items():
        observed = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        _require(observed == expected, f"Changed source artifact: {relative}")

    warm = evidence["mse_pretraining"]
    rank = evidence["ranking_fine_tuning"]
    for field in ("historical_optimizer_class", "historical_weight_decay",
                  "historical_decoupled_weight_decay", "historical_source_sha256"):
        _require(warm[field] is None, f"Missing warm-stage evidence was imputed: {field}")
    warm_dir, rank_dir = root / warm["artifact_dir"], root / rank["artifact_dir"]
    wc, rc = read_json(warm_dir / "config.json"), read_json(rank_dir / "config.json")
    for config in (wc, rc):
        _require(config["source_manifest_sha256"] == evidence["dataset_manifest_sha256"],
                 "Training data identity changed")
    for key, expected in warm["recorded_configuration"].items():
        _require(wc[key] == expected, f"Warm configuration mismatch: {key}")
    _require(rc["warm_model_sha256"] == rank["warm_model_sha256"] ==
             hashlib.sha256((warm_dir / "best_model_state.pt").read_bytes()).hexdigest(),
             "Selected model no longer binds the supplied warm checkpoint")
    for name in ("architecture.json", "scalers.json"):
        _require((warm_dir / name).read_bytes() == (rank_dir / name).read_bytes(),
                 f"Warm-to-ranking {name} identity changed")

    history = read_json(warm_dir / "training_history.json")
    selected_restart = min(history, key=lambda item: item["best_validation_scaled_mse"])
    selected_epoch = min(selected_restart["history"], key=lambda item: item["validation_scaled_mse"])
    _require(selected_restart["restart"] == warm["selected_restart_zero_based"] and
             selected_epoch["epoch"] == warm["selected_epoch_within_restart"],
             "Warm checkpoint selection history mismatch")
    _require(selected_epoch["validation_scaled_mse"] == warm["best_validation_scaled_mse"] ==
             read_json(warm_dir / "metrics.json")["best_validation_scaled_mse"],
             "Warm selected validation value mismatch")

    source = (root / RANK_SCRIPT).read_text(encoding="utf-8")
    _require(evidence["source_sha256"][RANK_SCRIPT] == rank["historical_source_sha256"],
             "Historical ranking source binding changed")
    calls = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call)
             and ast.unparse(node.func) in ("torch.optim.Adam", "torch.optim.AdamW")]
    _require(len(calls) == 1 and ast.unparse(calls[0].func) == "torch.optim.Adam" and
             [kw.arg for kw in calls[0].keywords] == ["lr"],
             "Recovered historical optimizer call changed")
    _require(rank["historical_optimizer_class"] == "torch.optim.Adam" and
             rank["historical_weight_decay"] == 0.0 and
             rank["historical_decoupled_weight_decay"] is False,
             "Historical ranking constructor-default account changed")
    _require(not warm["optimizer_state_saved"] and not rank["optimizer_state_saved"],
             "Model-parameter checkpoints must not be described as optimizer states")
    for key in ("epochs", "group_batch_size", "learning_rate", "seed"):
        _require(rank[key] == rc[key], f"Ranking launch/config mismatch: {key}")

    selection_key = _selection_key(source)
    metrics = read_json(rank_dir / "metrics.json")
    selected = min([row for row in read_json(rank_dir / "training_history.json") if row["eligible"]],
                   key=lambda row: selection_key(row["validation"]))
    _require(selection_key(selected["validation"]) < selection_key(metrics["warm_start_validation"]),
             "Saved ranking selection did not improve on warm validation")
    _require(selected["epoch"] == rank["selected_epoch"] == metrics["selected_epoch"] ==
             read_json(rank_dir / "acceptance.json")["selected_epoch"] ==
             rank["recorded_completion"]["selected_epoch"] == 17,
             "Epoch-17 source/run/model selection mismatch")
    _require(selected["validation"] == metrics["selected_validation"],
             "Selected validation metrics differ from epoch-17 history")
    return {"status": "PASS", "warm_checkpoint_lineage": "verified",
            "warm_historical_optimizer": "unresolved", "ranking_historical_optimizer": "torch.optim.Adam",
            "ranking_weight_decay_from_constructor_default": 0.0,
            "ranking_selected_epoch": selected["epoch"], "training_or_inference_executed": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the retained evidence (the only operation).")
    parser.parse_args()
    print(json.dumps(verify(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
