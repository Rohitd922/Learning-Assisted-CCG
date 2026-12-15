from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


SCRIPT_PATH = Path(__file__).resolve()
EXPERIMENT_ROOT = SCRIPT_PATH.parents[2]
REPO_ROOT = EXPERIMENT_ROOT.parent
TRAINING_MODULE_PATH = SCRIPT_PATH.parent / "py_training_deepset_all_sizes.py"
SOURCE_RUN = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_v9_exact_id_shared_ranking"
    / "knapsack_v9_warmsplit_exact_id_shared_ranking_20260831"
)
SOURCE_MODEL_DIR = SOURCE_RUN / "shared" / "scaleaware_rank"
WARM_ROOT = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_joint_shared_v9"
    / "knapsack_neur2ro_joint_shared_v9_20260830"
    / "wider48"
)
DEFAULT_DESTINATION = (
    EXPERIMENT_ROOT
    / "artifacts"
    / "second_stage_deepset"
    / "deepset_v15p1_solver_ready"
    / "knapsack_v15p1_scaleaware_rank_20260901"
)
SIZES = (20, 30, 40, 50, 60, 70, 80)
INPUT_NAMES = ("x_vars", "xi_vars", "x_mask", "xi_mask")
X_FEATURE_ORDER = (
    "x",
    "f",
    "p_bar",
    "t",
    "p_hat",
    "w",
    "original_capacity",
    "gamma",
)
XI_FEATURE_ORDER = (
    "uncertainty",
    "f",
    "p_bar",
    "t",
    "p_hat",
    "w",
    "original_capacity",
    "gamma",
)
EXPECTED_CHECKPOINT_SHA256 = (
    "1c87f5edba20d8c7d5e057cb6cb2103644cdc6ddf7e89ec91b07f23845629af1"
)
EXPECTED_DIMS = {
    "phi_x_dims": [48, 24],
    "rho_x_dims": [64, 16],
    "phi_xi_dims": [48, 24],
    "rho_xi_dims": [64, 16],
    "value_dims": [16],
}
REQUIRED_SIZE_FILES = (
    "best_model.pth",
    "model.pth",
    "model.onnx",
    "model_architecture.txt",
    "onnx_io_spec.json",
    "config.json",
    "metrics.json",
    "status.json",
    "x_set_scaler.pkl",
    "xi_set_scaler.pkl",
    "output_scaler.pkl",
)
PARITY_ABSOLUTE_TOLERANCE = 1.0e-5
PARITY_CASES_PER_SIZE = 12


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_hash(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_state(path: Path) -> dict[str, torch.Tensor]:
    try:
        raw = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        raw = torch.load(path, map_location="cpu")
    if not isinstance(raw, Mapping):
        raise TypeError(f"Checkpoint is not a state_dict mapping: {path}")
    state = {str(key): value.detach().cpu() for key, value in raw.items()}
    if not state or not all(torch.is_tensor(value) for value in state.values()):
        raise TypeError(f"Checkpoint has non-tensor or empty state: {path}")
    if not all(bool(torch.isfinite(value).all()) for value in state.values()):
        raise ValueError(f"Checkpoint contains nonfinite tensors: {path}")
    return state


def state_fingerprint(state: Mapping[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("utf-8"))
        digest.update(json.dumps(list(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def import_training_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "v15p1_solver_training_module", TRAINING_MODULE_PATH
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import training module: {TRAINING_MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def validate_source_contract() -> dict[str, Any]:
    gate_path = SOURCE_RUN / "internal_promotion_gate.json"
    summary_path = SOURCE_RUN / "summary.json"
    status_path = SOURCE_MODEL_DIR / "status.json"
    config_path = SOURCE_MODEL_DIR / "config.json"
    metrics_path = SOURCE_MODEL_DIR / "metrics.json"
    checkpoint_path = SOURCE_MODEL_DIR / "best_model.pth"
    for path in (
        gate_path,
        summary_path,
        status_path,
        config_path,
        metrics_path,
        checkpoint_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    gate = read_json(gate_path)
    summary = read_json(summary_path)
    status = read_json(status_path)
    config = read_json(config_path)
    metrics = read_json(metrics_path)
    checkpoint_hash = sha256(checkpoint_path)
    if gate.get("status") != "pass" or gate.get("promoted_candidate") != "scaleaware_rank":
        raise RuntimeError("V15.1 internal gate did not promote scaleaware_rank")
    if status.get("status") != "completed" or status.get("ablation") != "scaleaware_rank":
        raise RuntimeError("V15.1 scaleaware_rank training is not terminal-complete")
    if status.get("best_model_sha256") != checkpoint_hash:
        raise RuntimeError("V15.1 status/checkpoint hash binding changed")
    if checkpoint_hash != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError(
            "V15.1 promoted checkpoint differs from the audited checkpoint: "
            f"{checkpoint_hash}"
        )
    if summary.get("status") != "completed_internal_v9_training_no_external_evaluation_no_solver":
        raise RuntimeError("V15.1 terminal summary status changed")
    if summary.get("external_evaluation_or_solver_launched") is not False:
        raise RuntimeError("V15.1 source claims an external evaluator or solver was launched")
    if config.get("aggregation") != "sum" or config.get("target_column") != "second_stage_obj":
        raise RuntimeError("V15.1 aggregation/target contract is not solver-compatible")
    selected = config.get("selected_architecture", {})
    if selected.get("name") != "wider48" or selected.get("requires_new_milp_hardcode") is not False:
        raise RuntimeError("V15.1 selected architecture is not the audited wider48 embedding")
    nnp = config.get("nn_params", {})
    if int(nnp.get("x_in_dim", -1)) != 8 or int(nnp.get("xi_in_dim", -1)) != 8:
        raise RuntimeError("V15.1 input widths changed")
    for key, expected in EXPECTED_DIMS.items():
        if list(nnp.get(key, [])) != expected:
            raise RuntimeError(f"V15.1 architecture changed at {key}")
    if bool(nnp.get("phi_relu_on_last", True)) is not True:
        raise RuntimeError("V15.1 phi is no longer the supported ReLU path")
    if bool(nnp.get("rho_relu_on_last", True)) is not True:
        raise RuntimeError("V15.1 rho is no longer the supported ReLU path")
    if bool(nnp.get("embedding_bias", True)) is not True:
        raise RuntimeError("V15.1 embedding bias contract changed")

    return {
        "gate_path": gate_path,
        "summary_path": summary_path,
        "status_path": status_path,
        "config_path": config_path,
        "metrics_path": metrics_path,
        "checkpoint_path": checkpoint_path,
        "gate": gate,
        "summary": summary,
        "status": status,
        "config": config,
        "metrics": metrics,
        "checkpoint_sha256": checkpoint_hash,
    }


def build_model(module: Any, config: Mapping[str, Any], state: Mapping[str, torch.Tensor]) -> Any:
    nnp = copy.deepcopy(config["nn_params"])
    nnp["phi_relu_on_last"] = True
    nnp["rho_relu_on_last"] = True
    nnp["embedding_bias"] = True
    model = module.build_deepset_model(
        x_in_dim=8,
        xi_in_dim=8,
        nn_params=nnp,
        aggregation="sum",
    ).cpu()
    compatible, reason = module.state_dict_is_compatible(model, state)
    if not compatible:
        raise RuntimeError(f"V15.1 config/checkpoint mismatch: {reason}")
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def validate_architecture_text(text: str) -> None:
    if "Neur2RODeepSet(" not in text:
        raise RuntimeError("Materialized architecture is not Neur2RODeepSet")
    forbidden = ("BatchNorm", "Dropout", "LeakyReLU", "Tanh", "Sigmoid", "GELU")
    present = [name for name in forbidden if name in text]
    if present:
        raise RuntimeError(f"Unsupported modules in materialized architecture: {present}")
    if text.count("Linear(") != 10 or text.count("ReLU()") != 9:
        raise RuntimeError("Materialized wider48 Linear/ReLU counts changed")


def export_onnx(model: Any, size: int, destination: Path) -> None:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260901 + size)
    x = torch.rand((1, size, 8), generator=generator, dtype=torch.float32)
    xi = torch.rand((1, size, 8), generator=generator, dtype=torch.float32)
    x_mask = torch.ones((1, size), dtype=torch.float32)
    xi_mask = torch.ones((1, size), dtype=torch.float32)
    dynamic_axes = {
        "x_vars": {0: "batch_size", 1: "num_x_items"},
        "xi_vars": {0: "batch_size", 1: "num_xi_items"},
        "x_mask": {0: "batch_size", 1: "num_x_items"},
        "xi_mask": {0: "batch_size", 1: "num_xi_items"},
        "output": {0: "batch_size"},
    }
    kwargs = {
        "input_names": list(INPUT_NAMES),
        "output_names": ["output"],
        "dynamic_axes": dynamic_axes,
        "opset_version": 18,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(
            model,
            (x, xi, x_mask, xi_mask),
            str(destination),
            dynamo=False,
            **kwargs,
        )
    except TypeError:
        torch.onnx.export(
            model,
            (x, xi, x_mask, xi_mask),
            str(destination),
            **kwargs,
        )


def parity_inputs(size: int) -> list[dict[str, np.ndarray]]:
    rng = np.random.default_rng(2026090100 + size)
    cases: list[dict[str, np.ndarray]] = []
    for case_index in range(PARITY_CASES_PER_SIZE):
        batch = 1 + case_index % 3
        length = size if case_index < 6 else max(2, size - (case_index % 5))
        if case_index == 0:
            x = np.zeros((batch, length, 8), dtype=np.float32)
            xi = np.zeros((batch, length, 8), dtype=np.float32)
        elif case_index == 1:
            x = np.ones((batch, length, 8), dtype=np.float32)
            xi = np.ones((batch, length, 8), dtype=np.float32)
        else:
            x = rng.uniform(-0.10, 1.10, size=(batch, length, 8)).astype(np.float32)
            xi = rng.uniform(-0.10, 1.10, size=(batch, length, 8)).astype(np.float32)
        x_mask = np.ones((batch, length), dtype=np.float32)
        xi_mask = np.ones((batch, length), dtype=np.float32)
        for row in range(batch):
            active_x = max(1, length - ((case_index + row) % max(1, length // 3 + 1)))
            active_xi = max(1, length - ((2 * case_index + row) % max(1, length // 2 + 1)))
            x_mask[row, active_x:] = 0.0
            xi_mask[row, active_xi:] = 0.0
        cases.append(
            {
                "x_vars": np.ascontiguousarray(x),
                "xi_vars": np.ascontiguousarray(xi),
                "x_mask": np.ascontiguousarray(x_mask),
                "xi_mask": np.ascontiguousarray(xi_mask),
            }
        )
    return cases


def validate_onnx_and_parity(model: Any, onnx_path: Path, size: int) -> dict[str, Any]:
    import onnx
    import onnxruntime as ort

    graph = onnx.load(str(onnx_path))
    onnx.checker.check_model(graph)
    if [value.name for value in graph.graph.input] != list(INPUT_NAMES):
        raise RuntimeError(f"ONNX input order changed for size {size}")
    if [value.name for value in graph.graph.output] != ["output"]:
        raise RuntimeError(f"ONNX output order changed for size {size}")
    opsets = [int(item.version) for item in graph.opset_import if item.domain in ("", "ai.onnx")]
    if opsets != [18]:
        raise RuntimeError(f"ONNX opset changed for size {size}: {opsets}")
    input_ranks = {value.name: len(value.type.tensor_type.shape.dim) for value in graph.graph.input}
    if input_ranks != {"x_vars": 3, "xi_vars": 3, "x_mask": 2, "xi_mask": 2}:
        raise RuntimeError(f"ONNX input ranks changed for size {size}: {input_ranks}")

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected ONNX Runtime providers for size {size}")
    if [value.name for value in session.get_inputs()] != list(INPUT_NAMES):
        raise RuntimeError(f"ONNX Runtime input order changed for size {size}")

    cases: list[dict[str, Any]] = []
    for case_index, inputs in enumerate(parity_inputs(size)):
        with torch.no_grad():
            pth = model(
                torch.from_numpy(inputs["x_vars"]),
                torch.from_numpy(inputs["xi_vars"]),
                torch.from_numpy(inputs["x_mask"]),
                torch.from_numpy(inputs["xi_mask"]),
            ).detach().cpu().numpy()
        onnx_value = session.run(["output"], inputs)[0]
        if pth.shape != onnx_value.shape or pth.ndim != 2 or pth.shape[1] != 1:
            raise RuntimeError(f"PTH/ONNX output shape mismatch for size {size}, case {case_index}")
        if not np.all(np.isfinite(pth)) or not np.all(np.isfinite(onnx_value)):
            raise RuntimeError(f"PTH/ONNX produced nonfinite output for size {size}")
        difference = np.abs(pth.astype(np.float64) - onnx_value.astype(np.float64))
        max_absolute = float(np.max(difference))
        denominator = np.maximum(
            np.maximum(np.abs(pth.astype(np.float64)), np.abs(onnx_value.astype(np.float64))),
            1.0e-8,
        )
        max_relative = float(np.max(difference / denominator))
        input_hash = hashlib.sha256()
        for name in INPUT_NAMES:
            input_hash.update(name.encode("utf-8"))
            input_hash.update(inputs[name].tobytes())
        cases.append(
            {
                "case_index": case_index,
                "batch_size": int(pth.shape[0]),
                "input_bundle_sha256": input_hash.hexdigest(),
                "max_absolute_error": max_absolute,
                "max_relative_error": max_relative,
            }
        )
    maximum = max(row["max_absolute_error"] for row in cases)
    maximum_relative = max(row["max_relative_error"] for row in cases)
    if not math.isfinite(maximum) or maximum > PARITY_ABSOLUTE_TOLERANCE:
        raise RuntimeError(
            f"PTH/ONNX parity failed for size {size}: max_abs={maximum:.9g}"
        )
    return {
        "size": size,
        "status": "pass",
        "case_count": len(cases),
        "absolute_tolerance": PARITY_ABSOLUTE_TOLERANCE,
        "max_absolute_error": maximum,
        "max_relative_error": maximum_relative,
        "onnx_checker": "pass",
        "onnxruntime_provider": "CPUExecutionProvider",
        "cases": cases,
    }


def build_size_config(
    warm_config: Mapping[str, Any],
    source: Mapping[str, Any],
    destination: Path,
    size: int,
    created_utc: str,
    state_digest: str,
) -> dict[str, Any]:
    config = copy.deepcopy(warm_config)
    config["data_root"] = str(Path(source["config"]["data_root"]).resolve())
    config["instance_sizes"] = [size]
    config["instance_size"] = size
    config["artifact_dir"] = str((destination / f"size_{size}").resolve())
    config["experiment_group"] = "deepset_v15p1_solver_ready"
    config["run_tag"] = destination.name
    config["aggregation"] = "sum"
    config["target_column"] = "second_stage_obj"
    config.setdefault("nn_params", {})["max_items"] = size
    config["nn_params"]["phi_relu_on_last"] = True
    config["nn_params"]["rho_relu_on_last"] = True
    config["nn_params"]["embedding_bias"] = True
    config["selected_architecture"] = {
        "name": "wider48_v15p1_scaleaware_rank",
        "base_architecture": "wider48",
        "requires_new_milp_hardcode": False,
        "linear_relu_sum_embedding_compatible": True,
    }
    config["export_onnx"] = True
    config["onnx_exporter"] = "legacy"
    config["onnx_opset_version"] = 18
    config["onnx_dynamic_shapes"] = True
    config["onnx_verify"] = True
    config["onnx_verify_runtime"] = True
    config["onnx_export_device"] = "cpu"
    config["v15p1_solver_materialization"] = {
        "created_utc": created_utc,
        "source_checkpoint_path": str(source["checkpoint_path"].resolve()),
        "source_checkpoint_sha256": source["checkpoint_sha256"],
        "checkpoint_state_fingerprint": state_digest,
        "source_internal_gate_path": str(source["gate_path"].resolve()),
        "source_internal_gate_sha256": sha256(source["gate_path"]),
        "promoted_candidate": "scaleaware_rank",
        "per_size_warm_config_basis": str((WARM_ROOT / f"size_{size}" / "config.json").resolve()),
        "instance_size_and_max_items_corrected_for_solver": True,
        "same_shared_checkpoint_all_sizes": True,
        "pth_onnx_parity_required": True,
        "julia_jump_gurobi_fixed_input_parity_required_before_benchmark": True,
        "benchmark_solver_launched_by_materializer": False,
    }
    return config


def file_record(path: Path, *, final_path: Path | None = None) -> dict[str, Any]:
    return {
        "path": str((final_path or path).resolve()),
        "bytes": int(path.stat().st_size),
        "sha256": sha256(path),
    }


def verify_existing(destination: Path, rerun_parity: bool = True) -> dict[str, Any]:
    manifest_path = destination / "artifact_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("status") != "pth_onnx_parity_pass":
        raise RuntimeError(f"Existing V15.1 materialization is not passing: {manifest_path}")
    if manifest.get("source_checkpoint_sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("Existing V15.1 materialization checkpoint binding changed")
    if [int(row.get("size", -1)) for row in manifest.get("artifacts", [])] != list(SIZES):
        raise RuntimeError("Existing V15.1 materialization size set changed")
    for artifact in manifest["artifacts"]:
        size = int(artifact["size"])
        size_dir = destination / f"size_{size}"
        for name in REQUIRED_SIZE_FILES:
            path = size_dir / name
            expected = artifact.get("files", {}).get(name, {})
            if (
                not path.is_file()
                or int(path.stat().st_size) != int(expected.get("bytes", -1))
                or sha256(path) != expected.get("sha256")
            ):
                raise RuntimeError(f"Existing immutable artifact changed: {path}")
        cfg = read_json(size_dir / "config.json")
        if (
            int(cfg.get("instance_size", -1)) != size
            or list(cfg.get("instance_sizes", [])) != [size]
            or int(cfg.get("nn_params", {}).get("max_items", -1)) != size
            or cfg.get("selected_architecture", {}).get("requires_new_milp_hardcode") is not False
        ):
            raise RuntimeError(f"Existing V15.1 config contract changed for size {size}")

    if rerun_parity:
        source = validate_source_contract()
        module = import_training_module()
        state = load_state(source["checkpoint_path"])
        model = build_model(module, source["config"], state)
        parity_rows = [
            validate_onnx_and_parity(model, destination / f"size_{size}" / "model.onnx", size)
            for size in SIZES
        ]
        if any(row["status"] != "pass" for row in parity_rows):
            raise RuntimeError("Existing V15.1 materialization parity no longer passes")
    print(f"[OK] verified immutable V15.1 solver artifacts: {destination}")
    return manifest


def materialize(destination: Path) -> dict[str, Any]:
    if destination.exists():
        return verify_existing(destination, rerun_parity=True)
    staging = destination.with_name(destination.name + ".staging")
    if staging.exists():
        raise RuntimeError(f"Stale V15.1 staging directory exists: {staging}")

    source = validate_source_contract()
    module = import_training_module()
    state = load_state(source["checkpoint_path"])
    state_digest = state_fingerprint(state)
    model = build_model(module, source["config"], state)
    architecture_text = str(model) + "\n"
    validate_architecture_text(architecture_text)
    created_utc = datetime.now(timezone.utc).isoformat()
    staging.mkdir(parents=True, exist_ok=False)
    artifact_rows: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    try:
        for size in SIZES:
            warm_dir = WARM_ROOT / f"size_{size}"
            warm_config_path = warm_dir / "config.json"
            warm_config = read_json(warm_config_path)
            if (
                int(warm_config.get("instance_size", -1)) != size
                or int(warm_config.get("nn_params", {}).get("max_items", -1)) != size
            ):
                raise RuntimeError(f"Frozen V9 warm config is not size-correct: {warm_config_path}")
            scaler_sources = {
                "x_set_scaler.pkl": warm_dir / "x_set_scaler.pkl",
                "xi_set_scaler.pkl": warm_dir / "xi_set_scaler.pkl",
                "output_scaler.pkl": warm_dir / "output_scaler.pkl",
            }
            selected_scalers = {
                "x_set_scaler.pkl": SOURCE_MODEL_DIR / "x_set_scaler.pkl",
                "xi_set_scaler.pkl": SOURCE_MODEL_DIR / "xi_set_scaler.pkl",
                "output_scaler.pkl": SOURCE_MODEL_DIR / f"output_scaler_size_{size}.pkl",
            }
            for name, warm_path in scaler_sources.items():
                selected_path = selected_scalers[name]
                if not warm_path.is_file() or not selected_path.is_file():
                    raise FileNotFoundError(warm_path if not warm_path.is_file() else selected_path)
                if sha256(warm_path) != sha256(selected_path):
                    raise RuntimeError(
                        f"V15.1 selected/frozen V9 scaler mismatch for size {size}: {name}"
                    )

            size_dir = staging / f"size_{size}"
            size_dir.mkdir(parents=True, exist_ok=False)
            for name, source_path in scaler_sources.items():
                shutil.copy2(source_path, size_dir / name)
                if sha256(source_path) != sha256(size_dir / name):
                    raise RuntimeError(f"Scaler copy changed for size {size}: {name}")
            shutil.copy2(source["checkpoint_path"], size_dir / "best_model.pth")
            shutil.copy2(source["checkpoint_path"], size_dir / "model.pth")
            if sha256(size_dir / "best_model.pth") != EXPECTED_CHECKPOINT_SHA256:
                raise RuntimeError(f"Checkpoint copy changed for size {size}")
            (size_dir / "model_architecture.txt").write_text(
                architecture_text, encoding="utf-8"
            )
            config = build_size_config(
                warm_config,
                source,
                destination,
                size,
                created_utc,
                state_digest,
            )
            write_json(size_dir / "config.json", config)
            metrics = {
                "schema_version": 1,
                "status": "promoted_internal_v15p1_checkpoint_materialized_no_benchmark_solver",
                "instance_size": size,
                "promoted_candidate": "scaleaware_rank",
                "best_epoch": source["status"].get("best_epoch"),
                "source_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
                "validation": source["status"].get("selected_validation", {}).get(
                    "by_size", {}
                ).get(str(size)),
                "aggregate_validation": {
                    key: source["status"].get("selected_validation", {}).get(key)
                    for key in (
                        "scaled_mse",
                        "scaled_mae",
                        "original_mse",
                        "original_mae",
                        "normalized_top1_adversarial_regret",
                        "recall_at_5",
                        "spearman",
                    )
                },
                "selected_mse_cap": source["status"].get("selected_mse_cap"),
            }
            write_json(size_dir / "metrics.json", metrics)
            onnx_path = size_dir / "model.onnx"
            export_onnx(model, size, onnx_path)
            parity = validate_onnx_and_parity(model, onnx_path, size)
            parity_rows.append(parity)
            io_spec = {
                "format": "ONNX",
                "used_exporter": "legacy",
                "opset_version": 18,
                "device_used_for_export": "cpu",
                "input_order": list(INPUT_NAMES),
                "output_order": ["output"],
                "input_descriptions": {
                    "x_vars": "[batch_size, num_x_items, x_in_dim] float32",
                    "xi_vars": "[batch_size, num_xi_items, xi_in_dim] float32",
                    "x_mask": "[batch_size, num_x_items] float32",
                    "xi_mask": "[batch_size, num_xi_items] float32",
                },
                "output_descriptions": {"output": "[batch_size, 1] float32"},
                "feature_order": {
                    "x_vars": list(X_FEATURE_ORDER),
                    "xi_vars": list(XI_FEATURE_ORDER),
                },
                "export_timestamp": created_utc,
                "torch_version": torch.__version__,
                "onnx_sha256": sha256(onnx_path),
                "v15p1_source_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
                "pth_onnx_parity_status": "pass",
                "pth_onnx_parity_max_absolute_error": parity["max_absolute_error"],
            }
            write_json(size_dir / "onnx_io_spec.json", io_spec)
            status = {
                "status": "materialized_pth_onnx_parity_pass",
                "created_utc": created_utc,
                "instance_size": size,
                "source_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
                "checkpoint_state_fingerprint": state_digest,
                "pth_onnx_parity": parity,
                "static_julia_jump_embedding_schema_compatible": True,
                "julia_jump_gurobi_fixed_input_parity": "pending_separate_prebenchmark_gate",
                "benchmark_solver_launched": False,
            }
            write_json(size_dir / "status.json", status)
            missing = [name for name in REQUIRED_SIZE_FILES if not (size_dir / name).is_file()]
            if missing:
                raise RuntimeError(f"Incomplete V15.1 size_{size} artifact: {missing}")
            artifact_rows.append(
                {
                    "size": size,
                    "relative_dir": f"size_{size}",
                    "warm_config_basis": file_record(warm_config_path),
                    "files": {
                        name: file_record(
                            size_dir / name,
                            final_path=destination / f"size_{size}" / name,
                        )
                        for name in REQUIRED_SIZE_FILES
                    },
                    "checkpoint_state_fingerprint": state_digest,
                    "pth_onnx_parity": parity,
                }
            )

        checkpoint_hashes = {
            row["files"]["best_model.pth"]["sha256"] for row in artifact_rows
        }
        if checkpoint_hashes != {EXPECTED_CHECKPOINT_SHA256}:
            raise RuntimeError("Materialized shared checkpoint bytes differ across sizes")
        parity_report = {
            "schema_version": 1,
            "status": "pass",
            "created_utc": created_utc,
            "absolute_tolerance": PARITY_ABSOLUTE_TOLERANCE,
            "total_cases": sum(row["case_count"] for row in parity_rows),
            "global_max_absolute_error": max(
                row["max_absolute_error"] for row in parity_rows
            ),
            "global_max_relative_error": max(
                row["max_relative_error"] for row in parity_rows
            ),
            "sizes": parity_rows,
            "external_evaluation_performed": False,
            "julia_or_gurobi_invoked": False,
            "benchmark_solver_launched": False,
        }
        write_json(staging / "pth_onnx_parity_report.json", parity_report)
        manifest = {
            "schema_version": 1,
            "status": "pth_onnx_parity_pass",
            "created_utc": created_utc,
            "purpose": "Immutable seven-size solver packaging of promoted V15.1 scaleaware_rank",
            "artifact_root": str(destination.resolve()),
            "source_run": str(SOURCE_RUN.resolve()),
            "source_checkpoint": file_record(source["checkpoint_path"]),
            "source_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "source_checkpoint_state_fingerprint": state_digest,
            "source_bindings": {
                "internal_promotion_gate.json": file_record(source["gate_path"]),
                "summary.json": file_record(source["summary_path"]),
                "shared/scaleaware_rank/status.json": file_record(source["status_path"]),
                "shared/scaleaware_rank/config.json": file_record(source["config_path"]),
                "shared/scaleaware_rank/metrics.json": file_record(source["metrics_path"]),
            },
            "sizes": list(SIZES),
            "feature_order": {
                "x_vars": list(X_FEATURE_ORDER),
                "xi_vars": list(XI_FEATURE_ORDER),
            },
            "artifacts": artifact_rows,
            "pth_onnx_parity_report": file_record(
                staging / "pth_onnx_parity_report.json",
                final_path=destination / "pth_onnx_parity_report.json",
            ),
            "same_shared_checkpoint_bytes_all_sizes": True,
            "solver_embedding_readiness": {
                "linear_relu_sum_schema_compatible": True,
                "requires_new_milp_hardcode": False,
                "per_size_metadata_and_scalers_complete": True,
                "pth_onnx_parity_pass": True,
                "julia_jump_gurobi_fixed_input_parity": "pending",
                "benchmark_execution_authorized_by_this_manifest": False,
            },
            "benchmark_solver_launched": False,
        }
        manifest["contract_sha256"] = json_hash(
            {key: value for key, value in manifest.items() if key not in {"created_utc"}}
        )
        write_json(staging / "artifact_manifest.json", manifest)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, destination)
    except BaseException:
        # Leave staging intact for forensic inspection; never overwrite a partial run.
        raise
    print(f"[OK] materialized V15.1 solver artifacts: {destination}")
    print(
        "[OK] PTH/ONNX parity: "
        f"cases={parity_report['total_cases']} "
        f"max_abs={parity_report['global_max_absolute_error']:.9g}"
    )
    print("[INFO] No Julia, Gurobi, benchmark instance, or external evaluation was launched.")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Materialize the promoted V15.1 shared checkpoint into immutable, "
            "per-size solver artifacts and require PTH/ONNX parity."
        )
    )
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an existing immutable materialization; do not create one.",
    )
    parser.add_argument(
        "--no-rerun-parity",
        action="store_true",
        help="With --verify-only, verify hashes/configs without rerunning inference.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    destination = args.destination.resolve()
    if args.verify_only:
        verify_existing(destination, rerun_parity=not args.no_rerun_parity)
    else:
        materialize(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
