import copy
import gc
import glob
import gzip
import hashlib
import importlib.util
import json
import logging
import os
import random
import re
import warnings
import argparse
from ast import literal_eval
from collections import Counter, defaultdict
from datetime import date, datetime

# Keep this before importing numpy/torch/onnx stacks. On some Windows setups,
# PyTorch and ONNX/Intel libraries load duplicate OpenMP runtimes.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

try:
    import joblib
except ImportError:
    joblib = None
    import pickle


EXPERIMENT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


config = {
    "seed": 1,
    "strict_determinism": True,
    "split_ratio": {"train": 70, "val": 30},
    "data_root": os.path.join(EXPERIMENT_ROOT, "data", "training_consistent"),
    "categories": None,
    "experiment_group": "deepset_all_sizes",
    "run_tag": None,
    "instance_sizes": [20, 30, 40, 50, 60, 70, 80],
    "max_samples_per_size": None,
    "sequential_warm_start": True,
    "use_binary_cache": True,
    "rebuild_binary_cache": False,
    "validate_binary_cache": False,
    "export_onnx": True,
    "onnx_exporter": "legacy",  # one of: legacy, dynamo, auto
    "onnx_opset_version": 18,
    "onnx_dynamic_shapes": True,
    "onnx_export_device": "cpu",  # one of: cpu, model_device
    "onnx_verify": True,
    "onnx_verify_runtime": False,
    "aggregation": "sum",
    # In this standalone experiment folder the DeepSet is the second-stage
    # adversary surrogate, so the safe default is the second-stage target with
    # an instance-group split.
    "target_column": "second_stage_obj",
    "split_strategy": "group",  # one of: row, group
    "nn_params": {
        "phi_x_dims": [48, 24],
        "rho_x_dims": [64, 16],
        "phi_xi_dims": [48, 24],
        "rho_xi_dims": [64, 16],
        "value_dims": [16],
    },
    "training_params": {
        "epochs": 80,
        "batch_size": 512,
        "learning_rate": 1e-3,
        "optimizer": "adamw",  # one of: adam, adamw
        "weight_decay": 1e-5,
        "grad_clip_norm": 1.0,
        "loss": "mse",  # one of: mse, huber, smooth_l1
        "huber_delta": 1.0,
    },
    "lr_reduce_factor": 0.5,
    "patience": 8,
    "min_lr": 1e-7,
    "early_stop_lr_threshold": 1e-7,
    "early_stop_loss_threshold": None,
    "early_stop_monitor": "val",
    "early_stop_patience_epochs": 16,
    "early_stop_min_delta": 1e-8,
    "architecture_selection": {
        "enabled": True,
        # Stage 1: train same architecture harder before considering a larger network.
        "same_arch_restarts": 2,
        # Stage 2: evaluate larger alternatives only after Stage 1.
        "candidate_restarts": 1,
        "trial_seed_stride": 10000,
        "warm_start_first_trial": True,
        # Larger architecture is selected only if it beats same-architecture by this ratio.
        "min_relative_improvement_for_new_arch": 0.03,
        "candidates": [
            {
                "name": "wider_deepset_v1",
                "nn_params": {
                    "phi_x_dims": [64, 32],
                    "rho_x_dims": [128, 16],
                    "phi_xi_dims": [64, 32],
                    "rho_xi_dims": [128, 16],
                    "value_dims": [16],
                },
            }
        ],
    },
    "uncertainty_set_filter": {
        "enabled": False,
        "lower_bound": 0.0,
        "upper_bound": 1.0,
        "sum_lte_gamma": True,
        "require_nonnegative_gamma": True,
        "tolerance": 1e-5,
    },
    "csv_chunk_rows": 10000,
    "logging": {
        "log_every_n_files": 25,
        "log_every_n_batches": 50,
        "log_every_n_epochs": 1,
    },
}

CONSISTENT_STRONGER_PROFILE = {
    "data_root": os.path.join(EXPERIMENT_ROOT, "data", "training_consistent"),
    "experiment_group": "deepset_all_sizes_consistent",
    "training_params": {
        "epochs": 140,
        "batch_size": 384,
        "learning_rate": 7e-4,
        "optimizer": "adamw",
        "weight_decay": 5e-5,
        "grad_clip_norm": 1.0,
    },
    "target_column": "second_stage_obj",
    "split_strategy": "group",
    "lr_reduce_factor": 0.4,
    "patience": 10,
    "min_lr": 5e-8,
    "early_stop_lr_threshold": 5e-8,
    "early_stop_monitor": "val",
    "early_stop_patience_epochs": 28,
    "early_stop_min_delta": 1e-8,
    "architecture_selection": {
        "enabled": True,
        # Try harder with the current MILP-compatible architecture first.
        "same_arch_restarts": 3,
        # Only then test larger models.
        "candidate_restarts": 2,
        "min_relative_improvement_for_new_arch": 0.02,
    },
    "uncertainty_set_filter": {
        "enabled": True,
        "lower_bound": 0.0,
        "upper_bound": 1.0,
        "sum_lte_gamma": True,
        "require_nonnegative_gamma": True,
        "tolerance": 1e-5,
    },
}

CONSISTENT_MILP_SAFE_PROFILE = {
    "data_root": os.path.join(EXPERIMENT_ROOT, "data", "training_consistent"),
    # Keep this in the standard consistent group so downstream Julia scripts
    # that auto-pick "latest consistent run" resolve the new artifacts.
    "experiment_group": "deepset_all_sizes_consistent",
    "target_column": "second_stage_obj",
    "split_strategy": "group",
    # Moderately wider ReLU-only architecture. This increases capacity while
    # staying MILP-safe because the network is still Linear/ReLU + sum pooling.
    "nn_params": {
        "phi_x_dims": [48, 24],
        "rho_x_dims": [64, 16],
        "phi_xi_dims": [48, 24],
        "rho_xi_dims": [64, 16],
        "value_dims": [16],
    },
    "training_params": {
        "epochs": 150,
        "batch_size": 384,
        "learning_rate": 7e-4,
        "optimizer": "adamw",
        "weight_decay": 5e-5,
        "grad_clip_norm": 1.0,
        # Keep the earlier scaler flow unchanged and optimize the reported MSE
        # target directly.
        "loss": "mse",
        "huber_delta": 1.0,
    },
    "lr_reduce_factor": 0.4,
    "patience": 10,
    "min_lr": 5e-8,
    "early_stop_lr_threshold": 5e-8,
    "early_stop_monitor": "val",
    "early_stop_patience_epochs": 24,
    "early_stop_min_delta": 1e-8,
    # Disable larger-candidate promotion so selected_architecture always stays
    # on the MILP-safe structure above.
    "architecture_selection": {
        "enabled": False,
        "same_arch_restarts": 3,
    },
    "uncertainty_set_filter": {
        "enabled": True,
        "lower_bound": 0.0,
        "upper_bound": 1.0,
        "sum_lte_gamma": True,
        "require_nonnegative_gamma": True,
        "tolerance": 1e-5,
    },
}

REQUIRED_COLUMNS = [
    "f",
    "p_bar",
    "t",
    "p_hat",
    "w",
    "x",
    "uncertainty",
    "original_capacity",
    "gamma",
    "second_stage_obj",
    "seed",
]

SIZE_IN_PATH_PATTERN = re.compile(r"(?:^|[\\/])size_(\d+)(?:[\\/]|$)")
SIZE_DIR_NAME_PATTERN = re.compile(r"^size_(\d+)$")

# Feature order is explicit so spreadsheet/CSV columns map deterministically to model inputs.
X_INPUT_FEATURE_ORDER = ["x", "f", "p_bar", "t", "p_hat", "w", "original_capacity", "gamma"]
XI_INPUT_FEATURE_ORDER = [
    "uncertainty",
    "f",
    "p_bar",
    "t",
    "p_hat",
    "w",
    "original_capacity",
    "gamma",
]
BINARY_X_FEATURES = {"x"}
CACHE_VERSION = 2
CACHE_BASENAME = f"deepset_cache_v{CACHE_VERSION}"
NN_PARAM_KEYS = ("phi_x_dims", "rho_x_dims", "phi_xi_dims", "rho_xi_dims", "value_dims")

config["device"] = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def deep_update_dict(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update_dict(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def parse_csv_ints(raw_value):
    values = [tok.strip() for tok in str(raw_value).split(",") if tok.strip()]
    if not values:
        raise ValueError("Expected a non-empty comma-separated integer list.")
    return [int(v) for v in values]


def parse_csv_strings(raw_value):
    values = [tok.strip() for tok in str(raw_value).split(",") if tok.strip()]
    return values if values else None


def parse_runtime_args():
    parser = argparse.ArgumentParser(
        description="Train DeepSet models for knapsack second-stage objective prediction."
    )
    parser.add_argument(
        "--profile",
        choices=["default", "consistent_stronger", "consistent_milp_safe"],
        default="default",
        help="Apply a predefined training profile before manual overrides.",
    )
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--categories", type=str, default=None, help="Comma-separated categories.")
    parser.add_argument(
        "--instance-sizes",
        type=str,
        default=None,
        help="Comma-separated instance sizes, e.g. 20,30,40",
    )
    parser.add_argument("--max-samples-per-size", type=int, default=None)
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=None,
        help="Training fraction override; V8 uses 0.8 to match Neur2RO while grouping by instance.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--loss", choices=["mse", "huber", "smooth_l1"], default=None)
    parser.add_argument("--huber-delta", type=float, default=None)
    parser.add_argument("--same-arch-restarts", type=int, default=None)
    parser.add_argument("--candidate-restarts", type=int, default=None)
    parser.add_argument(
        "--min-relative-improvement-for-new-arch",
        type=float,
        default=None,
    )
    parser.add_argument("--disable-arch-search", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--validate-cache", action="store_true")
    parser.add_argument("--run-tag", type=str, default=None)
    parser.add_argument("--disable-onnx-export", action="store_true")
    parser.add_argument("--disable-onnx-verify", action="store_true")

    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[Args] Ignoring unknown arguments: {unknown}", flush=True)
    return args


def apply_runtime_overrides(cfg, args):
    if args.profile == "consistent_stronger":
        deep_update_dict(cfg, CONSISTENT_STRONGER_PROFILE)
    elif args.profile == "consistent_milp_safe":
        deep_update_dict(cfg, CONSISTENT_MILP_SAFE_PROFILE)

    if args.data_root is not None:
        cfg["data_root"] = args.data_root
    if args.categories is not None:
        cfg["categories"] = parse_csv_strings(args.categories)
    if args.instance_sizes is not None:
        cfg["instance_sizes"] = parse_csv_ints(args.instance_sizes)
    if args.max_samples_per_size is not None:
        cfg["max_samples_per_size"] = int(args.max_samples_per_size)
    if args.train_fraction is not None:
        train_fraction = float(args.train_fraction)
        if not 0.0 < train_fraction < 1.0:
            raise ValueError("--train-fraction must be strictly between 0 and 1.")
        cfg["split_ratio"] = {"train": train_fraction, "val": 1.0 - train_fraction}

    if args.epochs is not None:
        cfg["training_params"]["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["training_params"]["batch_size"] = int(args.batch_size)
    if args.learning_rate is not None:
        cfg["training_params"]["learning_rate"] = float(args.learning_rate)
    if args.weight_decay is not None:
        cfg["training_params"]["weight_decay"] = float(args.weight_decay)
    if args.loss is not None:
        cfg["training_params"]["loss"] = str(args.loss)
    if args.huber_delta is not None:
        cfg["training_params"]["huber_delta"] = float(args.huber_delta)

    if args.same_arch_restarts is not None:
        cfg["architecture_selection"]["same_arch_restarts"] = int(args.same_arch_restarts)
    if args.candidate_restarts is not None:
        cfg["architecture_selection"]["candidate_restarts"] = int(args.candidate_restarts)
    if args.min_relative_improvement_for_new_arch is not None:
        cfg["architecture_selection"]["min_relative_improvement_for_new_arch"] = float(
            args.min_relative_improvement_for_new_arch
        )
    if args.disable_arch_search:
        cfg["architecture_selection"]["enabled"] = False

    if args.rebuild_cache:
        cfg["rebuild_binary_cache"] = True
    if args.validate_cache:
        cfg["validate_binary_cache"] = True
    if args.run_tag is not None:
        cfg["run_tag"] = str(args.run_tag)
    if args.disable_onnx_export:
        cfg["export_onnx"] = False
    if args.disable_onnx_verify:
        cfg["onnx_verify"] = False


def build_unique_experiment_root(experiment_group="deepset_all_sizes", run_tag=None):
    stamp = f"exp_date_{date.today()}_time_{datetime.now().strftime('%H-%M-%S')}"
    if run_tag:
        sanitized_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", str(run_tag)).strip("_")
        if sanitized_tag:
            stamp = f"{stamp}_tag_{sanitized_tag}"

    experiments_root = os.environ.get(
        "DEEPSET_EXPERIMENT_ROOT_BASE",
        os.path.join("artifacts", "second_stage_deepset"),
    )
    base = os.path.join(experiments_root, experiment_group, stamp)
    candidate = base
    suffix = 1
    while os.path.exists(candidate):
        candidate = f"{base}_v{suffix:03d}"
        suffix += 1
    os.makedirs(candidate, exist_ok=False)
    return candidate


def indexed_backup_path(path):
    root, ext = os.path.splitext(path)
    idx = 1
    candidate = f"{root}_v{idx:03d}{ext}"
    while os.path.exists(candidate):
        idx += 1
        candidate = f"{root}_v{idx:03d}{ext}"
    return candidate


def backup_if_exists(path, logger=None):
    if not os.path.exists(path):
        return None
    backup_path = indexed_backup_path(path)
    os.replace(path, backup_path)
    if logger is not None:
        log_message(logger, f"[Indexing] Existing artifact moved to {backup_path}")
    return backup_path


def build_cache_signature():
    unc_filter = config.get("uncertainty_set_filter", {})
    return {
        "required_columns": tuple(REQUIRED_COLUMNS),
        "x_feature_order": tuple(X_INPUT_FEATURE_ORDER),
        "xi_feature_order": tuple(XI_INPUT_FEATURE_ORDER),
        "binary_x_features": tuple(sorted(BINARY_X_FEATURES)),
        "target_column": str(config.get("target_column", "second_stage_obj")),
        "split_strategy": str(config.get("split_strategy", "row")).lower(),
        "uncertainty_set_filter": (
            bool(unc_filter.get("enabled", False)),
            float(unc_filter.get("lower_bound", 0.0)),
            float(unc_filter.get("upper_bound", 1.0)),
            bool(unc_filter.get("sum_lte_gamma", True)),
            bool(unc_filter.get("require_nonnegative_gamma", True)),
            float(unc_filter.get("tolerance", 1e-6)),
        ),
    }


def validate_config(cfg):
    def validate_dim_list(name, dims):
        if not isinstance(dims, (list, tuple)) or len(dims) == 0:
            raise ValueError(f"{name} must be a non-empty list of positive integers.")
        if not all(int(d) > 0 for d in dims):
            raise ValueError(f"All entries in {name} must be positive integers.")

    if not cfg.get("instance_sizes"):
        raise ValueError("instance_sizes must be a non-empty list.")
    if not all(int(s) > 0 for s in cfg["instance_sizes"]):
        raise ValueError("All instance_sizes must be positive integers.")

    nnp = cfg.get("nn_params", {})
    for key in NN_PARAM_KEYS:
        validate_dim_list(f"nn_params.{key}", nnp.get(key))

    train_cfg = cfg["training_params"]
    if int(train_cfg["epochs"]) <= 0:
        raise ValueError("training_params.epochs must be > 0.")
    if int(train_cfg["batch_size"]) <= 0:
        raise ValueError("training_params.batch_size must be > 0.")
    if float(train_cfg["learning_rate"]) <= 0:
        raise ValueError("training_params.learning_rate must be > 0.")
    optimizer_name = str(train_cfg.get("optimizer", "adam")).lower()
    if optimizer_name not in {"adam", "adamw"}:
        raise ValueError("training_params.optimizer must be one of: adam, adamw.")
    if float(train_cfg.get("weight_decay", 0.0)) < 0:
        raise ValueError("training_params.weight_decay must be >= 0.")
    grad_clip_norm = train_cfg.get("grad_clip_norm", None)
    if grad_clip_norm is not None and float(grad_clip_norm) <= 0:
        raise ValueError("training_params.grad_clip_norm must be > 0 when provided.")
    loss_name = str(train_cfg.get("loss", "mse")).lower()
    if loss_name not in {"mse", "huber", "smooth_l1"}:
        raise ValueError("training_params.loss must be one of: mse, huber, smooth_l1.")
    huber_delta = float(train_cfg.get("huber_delta", 1.0))
    if huber_delta <= 0:
        raise ValueError("training_params.huber_delta must be > 0.")

    if cfg.get("csv_chunk_rows") is not None and int(cfg["csv_chunk_rows"]) <= 0:
        raise ValueError("csv_chunk_rows must be > 0 when provided.")

    target_column = str(cfg.get("target_column", "second_stage_obj"))
    if target_column not in REQUIRED_COLUMNS:
        raise ValueError(
            f"target_column must be one of the loaded CSV columns: {REQUIRED_COLUMNS}"
        )

    split_strategy = str(cfg.get("split_strategy", "row")).lower()
    if split_strategy not in {"row", "group"}:
        raise ValueError("split_strategy must be either 'row' or 'group'.")

    early_monitor = str(cfg.get("early_stop_monitor", "train")).lower()
    if early_monitor not in {"train", "val"}:
        raise ValueError("early_stop_monitor must be either 'train' or 'val'.")

    early_loss = cfg.get("early_stop_loss_threshold", None)
    if early_loss is not None and float(early_loss) <= 0:
        raise ValueError("early_stop_loss_threshold must be > 0 when provided.")

    early_lr = cfg.get("early_stop_lr_threshold", None)
    if early_lr is not None and float(early_lr) <= 0:
        raise ValueError("early_stop_lr_threshold must be > 0 when provided.")
    early_patience = cfg.get("early_stop_patience_epochs", None)
    if early_patience is not None and int(early_patience) <= 0:
        raise ValueError("early_stop_patience_epochs must be > 0 when provided.")
    early_min_delta = cfg.get("early_stop_min_delta", 0.0)
    if float(early_min_delta) < 0:
        raise ValueError("early_stop_min_delta must be >= 0.")

    lr_reduce_factor = float(cfg.get("lr_reduce_factor", 0.5))
    if not (0.0 < lr_reduce_factor < 1.0):
        raise ValueError("lr_reduce_factor must be in (0, 1).")
    if int(cfg.get("patience", 1)) <= 0:
        raise ValueError("patience must be > 0.")
    if float(cfg.get("min_lr", 0.0)) < 0:
        raise ValueError("min_lr must be >= 0.")

    uncertainty_filter = cfg.get("uncertainty_set_filter", {})
    if uncertainty_filter:
        lower_bound = float(uncertainty_filter.get("lower_bound", 0.0))
        upper_bound = float(uncertainty_filter.get("upper_bound", 1.0))
        if upper_bound < lower_bound:
            raise ValueError("uncertainty_set_filter upper_bound must be >= lower_bound.")
        if float(uncertainty_filter.get("tolerance", 1e-6)) < 0:
            raise ValueError("uncertainty_set_filter tolerance must be >= 0.")

    onnx_exporter = str(cfg.get("onnx_exporter", "legacy")).lower()
    if onnx_exporter not in {"legacy", "dynamo", "auto"}:
        raise ValueError("onnx_exporter must be one of: legacy, dynamo, auto.")

    onnx_opset = int(cfg.get("onnx_opset_version", 18))
    if onnx_opset <= 0:
        raise ValueError("onnx_opset_version must be a positive integer.")

    onnx_export_device = str(cfg.get("onnx_export_device", "cpu")).lower()
    if onnx_export_device not in {"cpu", "model_device"}:
        raise ValueError("onnx_export_device must be either 'cpu' or 'model_device'.")

    arch_sel = cfg.get("architecture_selection", {})
    if arch_sel:
        if int(arch_sel.get("same_arch_restarts", 1)) <= 0:
            raise ValueError("architecture_selection.same_arch_restarts must be > 0.")
        if int(arch_sel.get("candidate_restarts", 1)) <= 0:
            raise ValueError("architecture_selection.candidate_restarts must be > 0.")
        if int(arch_sel.get("trial_seed_stride", 1)) <= 0:
            raise ValueError("architecture_selection.trial_seed_stride must be > 0.")
        min_rel = float(arch_sel.get("min_relative_improvement_for_new_arch", 0.0))
        if min_rel < 0:
            raise ValueError(
                "architecture_selection.min_relative_improvement_for_new_arch must be >= 0."
            )
        candidates = arch_sel.get("candidates", [])
        if not isinstance(candidates, list):
            raise ValueError("architecture_selection.candidates must be a list.")
        for idx, cand in enumerate(candidates, start=1):
            cand_name = cand.get("name", f"candidate_{idx}")
            cand_nnp = cand.get("nn_params", {})
            for key in NN_PARAM_KEYS:
                validate_dim_list(
                    f"architecture_selection.candidates[{cand_name}].nn_params.{key}",
                    cand_nnp.get(key),
                )


def setup_logger(exp_dir, run_label="run"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sanitized = re.sub(r"[^A-Za-z0-9_-]+", "_", run_label)
    log_path = os.path.join(exp_dir, f"{sanitized}_train_{timestamp}.log")
    logger = logging.getLogger(f"deepset_train_{sanitized}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    stream_handler = logging.StreamHandler()
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger, log_path


def log_message(logger, message, level="info"):
    if logger is None:
        print(message, flush=True)
        return
    getattr(logger, level)(message)


def close_logger(logger):
    if logger is None:
        return
    handlers = list(logger.handlers)
    for handler in handlers:
        logger.removeHandler(handler)
        handler.close()


def set_seed(seed, strict_determinism=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if strict_determinism:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)


def parse_list(cell):
    if isinstance(cell, str):
        return np.asarray(literal_eval(cell), dtype=np.float64)
    return np.asarray(cell, dtype=np.float64)


def validate_uncertainty_row(uncertainty, gamma, filter_cfg):
    if not filter_cfg or not bool(filter_cfg.get("enabled", False)):
        return

    tol = float(filter_cfg.get("tolerance", 1e-5))
    lower_bound = float(filter_cfg.get("lower_bound", 0.0))
    upper_bound = float(filter_cfg.get("upper_bound", 1.0))

    if bool(filter_cfg.get("require_nonnegative_gamma", True)) and gamma < -tol:
        raise ValueError(f"Invalid gamma value: {gamma}")

    if np.any(uncertainty < (lower_bound - tol)):
        raise ValueError("uncertainty has entries below the configured lower bound")
    if np.any(uncertainty > (upper_bound + tol)):
        raise ValueError("uncertainty has entries above the configured upper bound")

    if bool(filter_cfg.get("sum_lte_gamma", True)):
        unc_sum = float(np.sum(uncertainty, dtype=np.float64))
        if unc_sum > (gamma + tol):
            raise ValueError("uncertainty sum exceeds gamma tolerance")


def infer_size_from_path(file_path):
    match = SIZE_IN_PATH_PATTERN.search(file_path)
    if match:
        return int(match.group(1))
    return None


def resolve_categories(data_root, categories):
    if categories:
        return categories
    return sorted(
        name for name in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, name))
    )


def get_train_fraction(split_ratio):
    train = float(split_ratio["train"])
    val = float(split_ratio["val"])
    if train <= 0 or val <= 0:
        raise ValueError("split_ratio train/val values must be positive.")
    return train / (train + val)


def collect_csv_files(data_root, categories, instance_sizes=None):
    size_set = set(instance_sizes) if instance_sizes else None
    csv_files = []

    categories = resolve_categories(data_root, categories)
    for category in categories:
        category_dir = os.path.join(data_root, category)
        if not os.path.isdir(category_dir):
            continue

        for name in sorted(os.listdir(category_dir)):
            match = SIZE_DIR_NAME_PATTERN.match(name)
            if not match:
                continue
            size = int(match.group(1))
            if size_set is not None and size not in size_set:
                continue

            size_dir = os.path.join(category_dir, name)
            csv_files.extend(glob.glob(os.path.join(size_dir, "**", "*.csv"), recursive=True))

    if csv_files:
        return sorted(csv_files)

    for name in sorted(os.listdir(data_root)):
        match = SIZE_DIR_NAME_PATTERN.match(name)
        if not match:
            continue
        size = int(match.group(1))
        if size_set is not None and size not in size_set:
            continue
        size_dir = os.path.join(data_root, name)
        csv_files.extend(glob.glob(os.path.join(size_dir, "**", "*.csv"), recursive=True))
    return sorted(csv_files)


def collect_size_directories(data_root, categories, instance_size):
    size_dirs = []
    size_name = f"size_{instance_size}"

    categories = resolve_categories(data_root, categories)
    for category in categories:
        category_dir = os.path.join(data_root, category)
        if not os.path.isdir(category_dir):
            continue
        size_dir = os.path.join(category_dir, size_name)
        if os.path.isdir(size_dir):
            size_dirs.append(size_dir)

    if size_dirs:
        return sorted(size_dirs)

    root_size_dir = os.path.join(data_root, size_name)
    if os.path.isdir(root_size_dir):
        size_dirs.append(root_size_dir)
    return sorted(size_dirs)


def stable_instance_digest(row):
    """Stable instance fingerprint for group splits, independent of CSV folder."""
    digest = hashlib.sha256()
    for col in ["f", "p_bar", "t", "p_hat", "w"]:
        values = parse_list(getattr(row, col))
        digest.update(np.round(values.astype(np.float64), 8).tobytes())
    for col in ["original_capacity", "gamma"]:
        value = np.asarray([float(getattr(row, col))], dtype=np.float64)
        digest.update(np.round(value, 8).tobytes())
    return digest.hexdigest()[:16]


def build_group_id(file_path, row, inferred_size):
    """Group all rows from the same generated instance for leakage-free validation."""
    seed = getattr(row, "seed", "unknown_seed")
    normalized = os.path.normpath(file_path)
    parts = normalized.split(os.sep)
    category = "unknown_category"
    for part in parts:
        if part in {
            "uncorrelated",
            "weakly_correlated",
            "almost_strongly_correlated",
            "strongly_correlated",
        }:
            category = part
            break
    size = inferred_size if inferred_size is not None else "unknown_size"
    return f"{category}|size_{size}|seed_{seed}|inst_{stable_instance_digest(row)}"


def get_cache_file_path(size_dir):
    ext = ".joblib" if joblib is not None else ".pkl.gz"
    return os.path.join(size_dir, f"{CACHE_BASENAME}{ext}")


def build_csv_manifest(csv_files):
    total_bytes = 0
    latest_mtime_ns = 0
    for file_path in csv_files:
        stat = os.stat(file_path)
        total_bytes += int(stat.st_size)
        latest_mtime_ns = max(latest_mtime_ns, int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9))))
    return {
        "count": int(len(csv_files)),
        "total_bytes": int(total_bytes),
        "latest_mtime_ns": int(latest_mtime_ns),
    }


def save_binary_cache(payload, cache_path):
    if joblib is not None:
        joblib.dump(payload, cache_path, compress=3)
        return
    with gzip.open(cache_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_binary_cache(cache_path):
    if joblib is not None:
        return joblib.load(cache_path)
    with gzip.open(cache_path, "rb") as f:
        return pickle.load(f)


def estimate_sample_memory_mb(x_samples, xi_samples, targets):
    x_bytes = sum(sample.nbytes for sample in x_samples)
    xi_bytes = sum(sample.nbytes for sample in xi_samples)
    target_bytes = int(np.asarray(targets).nbytes)
    return (x_bytes + xi_bytes + target_bytes) / (1024.0 * 1024.0)


def build_features_from_row(row):
    f = parse_list(row.f)
    p_bar = parse_list(row.p_bar)
    t = parse_list(row.t)
    p_hat = parse_list(row.p_hat)
    w = parse_list(row.w)
    x = parse_list(row.x)
    uncertainty = parse_list(row.uncertainty)

    n_items = len(x)
    if not all(len(vec) == n_items for vec in [f, p_bar, t, p_hat, w, uncertainty]):
        raise ValueError("Length mismatch in row-wise list features.")

    original_capacity = float(row.original_capacity)
    gamma = float(row.gamma)
    validate_uncertainty_row(
        uncertainty=uncertainty,
        gamma=gamma,
        filter_cfg=config.get("uncertainty_set_filter", {}),
    )

    feature_bank = {
        "x": x.astype(np.float32),
        "uncertainty": uncertainty.astype(np.float32),
        "f": f.astype(np.float32),
        "p_bar": p_bar.astype(np.float32),
        "t": t.astype(np.float32),
        "p_hat": p_hat.astype(np.float32),
        "w": w.astype(np.float32),
        "original_capacity": np.full(n_items, original_capacity, dtype=np.float32),
        "gamma": np.full(n_items, gamma, dtype=np.float32),
    }

    x_vars = np.column_stack([feature_bank[name] for name in X_INPUT_FEATURE_ORDER]).astype(np.float32)
    xi_vars = np.column_stack(
        [feature_bank[name] for name in XI_INPUT_FEATURE_ORDER]
    ).astype(np.float32)
    target_column = str(config.get("target_column", "second_stage_obj"))
    target = float(getattr(row, target_column))
    return x_vars, xi_vars, target, n_items


def load_multisize_samples(
    csv_files,
    max_samples_per_size=None,
    seed=1,
    logger=None,
    log_every_n_files=25,
    csv_chunk_rows=None,
):
    rng = np.random.default_rng(seed)
    dropped_rows = 0
    total_rows = 0
    rows_per_size = Counter()
    num_files = len(csv_files)

    if max_samples_per_size is None:
        x_samples = []
        xi_samples = []
        targets = []
        sample_sizes = []
        group_ids = []
    else:
        x_samples = defaultdict(list)
        xi_samples = defaultdict(list)
        targets = defaultdict(list)
        group_ids = defaultdict(list)
        seen_counts = defaultdict(int)

    for file_idx, file_path in enumerate(csv_files, start=1):
        if file_idx == 1 or file_idx % max(log_every_n_files, 1) == 0 or file_idx == num_files:
            log_message(logger, f"[DataLoad] Reading file {file_idx}/{num_files}: {file_path}")
        try:
            reader = pd.read_csv(
                file_path,
                usecols=REQUIRED_COLUMNS,
                chunksize=csv_chunk_rows if csv_chunk_rows and csv_chunk_rows > 0 else None,
            )
        except ValueError as exc:
            file_columns = list(pd.read_csv(file_path, nrows=0).columns)
            missing = [col for col in REQUIRED_COLUMNS if col not in file_columns]
            if missing:
                raise ValueError(
                    f"Missing required columns in {file_path}: {missing}. "
                    f"Expected at least: {REQUIRED_COLUMNS}"
                ) from exc
            raise
        chunks = [reader] if isinstance(reader, pd.DataFrame) else reader
        inferred_size = infer_size_from_path(file_path)
        for chunk_df in chunks:
            total_rows += len(chunk_df)
            if inferred_size is not None:
                rows_per_size[inferred_size] += len(chunk_df)

            for row in chunk_df.itertuples(index=False):
                try:
                    x_vars, xi_vars, target, n_items = build_features_from_row(row)
                except Exception:
                    dropped_rows += 1
                    continue

                if max_samples_per_size is None:
                    x_samples.append(x_vars)
                    xi_samples.append(xi_vars)
                    targets.append(target)
                    sample_sizes.append(n_items)
                    group_ids.append(build_group_id(file_path, row, inferred_size))
                    continue

                seen_counts[n_items] += 1
                bucket_size = len(x_samples[n_items])
                group_id = build_group_id(file_path, row, inferred_size)
                if bucket_size < max_samples_per_size:
                    x_samples[n_items].append(x_vars)
                    xi_samples[n_items].append(xi_vars)
                    targets[n_items].append(target)
                    group_ids[n_items].append(group_id)
                else:
                    swap_idx = rng.integers(0, seen_counts[n_items])
                    if swap_idx < max_samples_per_size:
                        x_samples[n_items][swap_idx] = x_vars
                        xi_samples[n_items][swap_idx] = xi_vars
                        targets[n_items][swap_idx] = target
                        group_ids[n_items][swap_idx] = group_id
        if file_idx == 1 or file_idx % max(log_every_n_files, 1) == 0 or file_idx == num_files:
            log_message(
                logger,
                (
                    f"[DataLoad] Completed file {file_idx}/{num_files} | "
                    f"rows_seen={total_rows} | dropped_rows={dropped_rows}"
                ),
            )

    if max_samples_per_size is not None:
        merged_x = []
        merged_xi = []
        merged_targets = []
        merged_group_ids = []
        sample_sizes = []
        for n_items in sorted(x_samples.keys()):
            merged_x.extend(x_samples[n_items])
            merged_xi.extend(xi_samples[n_items])
            merged_targets.extend(targets[n_items])
            merged_group_ids.extend(group_ids[n_items])
            sample_sizes.extend([n_items] * len(x_samples[n_items]))
        x_samples = merged_x
        xi_samples = merged_xi
        targets = merged_targets
        group_ids = merged_group_ids

    targets = np.asarray(targets, dtype=np.float32).reshape(-1, 1)
    return (
        x_samples,
        xi_samples,
        targets,
        sample_sizes,
        group_ids,
        dropped_rows,
        total_rows,
        dict(sorted(rows_per_size.items())),
    )


def apply_max_samples_per_size(
    x_samples,
    xi_samples,
    targets,
    sample_sizes,
    group_ids,
    max_samples_per_size,
    seed,
):
    if max_samples_per_size is None:
        return x_samples, xi_samples, targets, sample_sizes, group_ids

    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for idx, n_items in enumerate(sample_sizes):
        groups[n_items].append(idx)

    keep_indices = []
    for idx_list in groups.values():
        idx_arr = np.asarray(idx_list, dtype=np.int64)
        if len(idx_arr) > max_samples_per_size:
            idx_arr = rng.choice(idx_arr, size=max_samples_per_size, replace=False)
        keep_indices.extend(idx_arr.tolist())

    keep_indices = np.asarray(keep_indices, dtype=np.int64)
    rng.shuffle(keep_indices)

    x_filtered = [x_samples[i] for i in keep_indices]
    xi_filtered = [xi_samples[i] for i in keep_indices]
    targets_filtered = targets[keep_indices]
    sizes_filtered = [sample_sizes[i] for i in keep_indices]
    groups_filtered = [group_ids[i] for i in keep_indices]
    return x_filtered, xi_filtered, targets_filtered, sizes_filtered, groups_filtered


def load_or_build_size_dir_cache(
    size_dir,
    seed,
    logger,
    log_every_n_files,
    csv_chunk_rows,
    rebuild_cache=False,
    validate_cache=False,
):
    csv_files = sorted(glob.glob(os.path.join(size_dir, "**", "*.csv"), recursive=True))
    if not csv_files:
        return None, False

    cache_path = get_cache_file_path(size_dir)
    csv_manifest = build_csv_manifest(csv_files) if validate_cache else None
    expected_signature = build_cache_signature()

    if os.path.exists(cache_path) and not rebuild_cache:
        try:
            payload = load_binary_cache(cache_path)
            is_valid_version = payload.get("cache_version") == CACHE_VERSION
            cache_signature = payload.get("cache_signature")
            is_legacy_signature = cache_signature is None
            is_valid_signature = cache_signature == expected_signature
            is_valid_manifest = (not validate_cache) or payload.get("csv_manifest") == csv_manifest
            cache_count = len(payload.get("x_samples", []))
            shapes_match = (
                cache_count == len(payload.get("xi_samples", []))
                and cache_count == len(payload.get("sample_sizes", []))
                and cache_count == len(payload.get("group_ids", []))
                and cache_count == len(np.asarray(payload.get("targets", [])).reshape(-1))
            )
            if is_valid_version and is_valid_signature and is_valid_manifest and shapes_match:
                log_message(logger, f"[Cache] Using cached binary file: {cache_path}")
                return payload, True
            if is_legacy_signature:
                log_message(
                    logger,
                    f"[Cache] Rebuilding unsigned legacy cache so target/split settings are not reused silently: {cache_path}",
                    level="warning",
                )
            else:
                log_message(logger, f"[Cache] Rebuilding stale cache: {cache_path}")
        except Exception as exc:
            log_message(logger, f"[Cache] Failed to load cache ({cache_path}): {exc}", level="warning")

    log_message(logger, f"[Cache] Building binary cache from CSVs in: {size_dir}")
    x_samples, xi_samples, targets, sample_sizes, group_ids, dropped_rows, total_rows, rows_per_size = (
        load_multisize_samples(
            csv_files,
            max_samples_per_size=None,
            seed=seed,
            logger=logger,
            log_every_n_files=log_every_n_files,
            csv_chunk_rows=csv_chunk_rows,
        )
    )

    payload = {
        "cache_version": CACHE_VERSION,
        "cache_signature": expected_signature,
        "created_at": datetime.now().isoformat(),
        "size_dir": size_dir,
        "csv_file_count": int(len(csv_files)),
        "csv_manifest": csv_manifest,
        "x_samples": x_samples,
        "xi_samples": xi_samples,
        "targets": targets.astype(np.float32),
        "sample_sizes": np.asarray(sample_sizes, dtype=np.int32),
        "group_ids": np.asarray(group_ids, dtype=object),
        "dropped_rows": int(dropped_rows),
        "total_rows": int(total_rows),
        "rows_per_size": dict(rows_per_size),
    }
    save_binary_cache(payload, cache_path)
    log_message(logger, f"[Cache] Saved binary cache: {cache_path}")
    return payload, False


def load_instance_size_samples_with_cache(
    data_root,
    categories,
    instance_size,
    max_samples_per_size,
    seed,
    logger,
    log_every_n_files,
    csv_chunk_rows,
    rebuild_cache=False,
    validate_cache=False,
):
    size_dirs = collect_size_directories(data_root, categories, instance_size)
    if not size_dirs:
        return [], [], np.empty((0, 1), dtype=np.float32), [], [], 0, 0, {}, {
            "cache_hits": 0,
            "cache_misses": 0,
            "size_dirs": 0,
            "csv_files": 0,
        }

    merged_x = []
    merged_xi = []
    merged_targets_parts = []
    merged_sizes = []
    merged_group_ids = []
    total_rows = 0
    dropped_rows = 0
    rows_per_size = Counter()
    cache_hits = 0
    cache_misses = 0
    csv_files_total = 0

    for size_dir in size_dirs:
        payload, cache_hit = load_or_build_size_dir_cache(
            size_dir=size_dir,
            seed=seed,
            logger=logger,
            log_every_n_files=log_every_n_files,
            csv_chunk_rows=csv_chunk_rows,
            rebuild_cache=rebuild_cache,
            validate_cache=validate_cache,
        )
        if payload is None:
            continue

        cache_hits += int(cache_hit)
        cache_misses += int(not cache_hit)
        csv_files_total += int(payload.get("csv_file_count", 0))

        merged_x.extend(payload["x_samples"])
        merged_xi.extend(payload["xi_samples"])
        merged_targets_parts.append(np.asarray(payload["targets"], dtype=np.float32).reshape(-1, 1))
        merged_sizes.extend(np.asarray(payload["sample_sizes"], dtype=np.int32).tolist())
        merged_group_ids.extend([str(v) for v in np.asarray(payload["group_ids"], dtype=object).tolist()])

        total_rows += int(payload.get("total_rows", 0))
        dropped_rows += int(payload.get("dropped_rows", 0))
        rows_per_size.update(payload.get("rows_per_size", {}))

    if not merged_targets_parts:
        return [], [], np.empty((0, 1), dtype=np.float32), [], [], dropped_rows, total_rows, dict(rows_per_size), {
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "size_dirs": len(size_dirs),
            "csv_files": csv_files_total,
        }

    merged_targets = np.vstack(merged_targets_parts).astype(np.float32)
    merged_x, merged_xi, merged_targets, merged_sizes, merged_group_ids = apply_max_samples_per_size(
        merged_x,
        merged_xi,
        merged_targets,
        merged_sizes,
        merged_group_ids,
        max_samples_per_size=max_samples_per_size,
        seed=seed,
    )

    return (
        merged_x,
        merged_xi,
        merged_targets,
        merged_sizes,
        merged_group_ids,
        dropped_rows,
        total_rows,
        dict(sorted(rows_per_size.items())),
        {
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "size_dirs": len(size_dirs),
            "csv_files": csv_files_total,
        },
    )


def stratified_split(sample_sizes, train_ratio, seed):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for idx, n_items in enumerate(sample_sizes):
        groups[n_items].append(idx)

    train_idx = []
    val_idx = []
    for idx_list in groups.values():
        idx_arr = np.asarray(idx_list)
        rng.shuffle(idx_arr)
        if len(idx_arr) <= 1:
            cutoff = len(idx_arr)
        else:
            cutoff = int(round(len(idx_arr) * train_ratio))
            cutoff = max(1, min(len(idx_arr) - 1, cutoff))
        train_idx.extend(idx_arr[:cutoff].tolist())
        val_idx.extend(idx_arr[cutoff:].tolist())

    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def grouped_stratified_split(sample_sizes, group_ids, train_ratio, seed):
    rng = np.random.default_rng(seed)
    group_to_indices = defaultdict(list)
    group_to_size = {}
    for idx, (n_items, group_id) in enumerate(zip(sample_sizes, group_ids)):
        group_to_indices[group_id].append(idx)
        group_to_size[group_id] = n_items

    size_to_groups = defaultdict(list)
    for group_id, n_items in group_to_size.items():
        size_to_groups[n_items].append(group_id)

    train_idx = []
    val_idx = []
    for groups_for_size in size_to_groups.values():
        group_arr = np.asarray(groups_for_size, dtype=object)
        rng.shuffle(group_arr)
        if len(group_arr) <= 1:
            cutoff = len(group_arr)
        else:
            cutoff = int(round(len(group_arr) * train_ratio))
            cutoff = max(1, min(len(group_arr) - 1, cutoff))

        train_groups = set(group_arr[:cutoff].tolist())
        for group_id in group_arr:
            target = train_idx if group_id in train_groups else val_idx
            target.extend(group_to_indices[group_id])

    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def split_train_val_indices(sample_sizes, group_ids, train_ratio, seed, split_strategy):
    if str(split_strategy).lower() == "group":
        return grouped_stratified_split(sample_sizes, group_ids, train_ratio, seed)
    return stratified_split(sample_sizes, train_ratio, seed)


def compute_target_stats_by_size(sample_sizes, targets):
    target_values = targets.reshape(-1)
    stats = defaultdict(
        lambda: {"count": 0, "min": float("inf"), "max": float("-inf"), "sum": 0.0, "sumsq": 0.0}
    )

    for n_items, y in zip(sample_sizes, target_values):
        y_val = float(y)
        bucket = stats[n_items]
        bucket["count"] += 1
        bucket["min"] = min(bucket["min"], y_val)
        bucket["max"] = max(bucket["max"], y_val)
        bucket["sum"] += y_val
        bucket["sumsq"] += y_val * y_val

    per_size = {}
    for n_items in sorted(stats.keys()):
        bucket = stats[n_items]
        count = bucket["count"]
        mean = bucket["sum"] / count
        variance = max(bucket["sumsq"] / count - mean * mean, 0.0)
        per_size[n_items] = {
            "count": count,
            "min": bucket["min"],
            "max": bucket["max"],
            "mean": mean,
            "variance": variance,
        }
    return per_size


class OnlineMinMaxScaler:
    def __init__(self, eps=1e-8):
        self.min_ = None
        self.max_ = None
        self.eps = eps

    def partial_fit(self, x):
        if x.size == 0:
            return
        x_min = np.min(x, axis=0)
        x_max = np.max(x, axis=0)
        if self.min_ is None:
            self.min_ = x_min.copy()
            self.max_ = x_max.copy()
        else:
            self.min_ = np.minimum(self.min_, x_min)
            self.max_ = np.maximum(self.max_, x_max)

    def fit(self, arrays):
        for arr in arrays:
            self.partial_fit(arr)
        return self

    def transform(self, x):
        denom = np.maximum(self.max_ - self.min_, self.eps)
        return ((x - self.min_) / denom).astype(np.float32)

    def inverse_transform(self, x):
        denom = np.maximum(self.max_ - self.min_, self.eps)
        return (x * denom + self.min_).astype(np.float32)


def scale_samples_in_place(arrays, scaler, preserve_cols=None):
    preserve_cols = preserve_cols or []
    for i, arr in enumerate(arrays):
        scaled = scaler.transform(arr)
        if preserve_cols:
            scaled[:, preserve_cols] = arr[:, preserve_cols]
        arrays[i] = scaled


class DeepSetKnapsackDataset(Dataset):
    def __init__(self, x_samples, xi_samples, targets, indices):
        self.x_samples = x_samples
        self.xi_samples = xi_samples
        self.targets = np.asarray(targets, dtype=np.float32)
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        sample_idx = int(self.indices[idx])
        return self.x_samples[sample_idx], self.xi_samples[sample_idx], self.targets[sample_idx]


def collate_deepset_batch(batch):
    x_list, xi_list, y_list = zip(*batch)
    batch_size = len(batch)
    x_feat_dim = x_list[0].shape[1]
    xi_feat_dim = xi_list[0].shape[1]

    max_x_len = max(sample.shape[0] for sample in x_list)
    max_xi_len = max(sample.shape[0] for sample in xi_list)

    x_tensor = torch.zeros(batch_size, max_x_len, x_feat_dim, dtype=torch.float32)
    xi_tensor = torch.zeros(batch_size, max_xi_len, xi_feat_dim, dtype=torch.float32)
    x_mask = torch.zeros(batch_size, max_x_len, dtype=torch.float32)
    xi_mask = torch.zeros(batch_size, max_xi_len, dtype=torch.float32)

    for i, (x_vars, xi_vars) in enumerate(zip(x_list, xi_list)):
        x_len = x_vars.shape[0]
        xi_len = xi_vars.shape[0]
        x_tensor[i, :x_len] = torch.from_numpy(x_vars)
        xi_tensor[i, :xi_len] = torch.from_numpy(xi_vars)
        x_mask[i, :x_len] = 1.0
        xi_mask[i, :xi_len] = 1.0

    targets = torch.tensor(np.asarray(y_list), dtype=torch.float32)
    return (x_tensor, xi_tensor, x_mask, xi_mask), targets


def make_mlp(in_dim, hidden_dims, apply_relu_to_last=True, bias=True):
    layers = []
    last = in_dim
    for i, out_dim in enumerate(hidden_dims):
        layers.append(nn.Linear(last, out_dim, bias=bias))
        if i < len(hidden_dims) - 1 or apply_relu_to_last:
            layers.append(nn.ReLU())
        last = out_dim
    return nn.Sequential(*layers)


class SetEmbedder(nn.Module):
    def __init__(
        self,
        in_dim,
        phi_dims,
        rho_dims,
        aggregation="sum",
        phi_relu_on_last=True,
        rho_relu_on_last=True,
        embedding_bias=True,
    ):
        super().__init__()
        self.aggregation = aggregation
        self.phi_relu_on_last = bool(phi_relu_on_last)
        self.rho_relu_on_last = bool(rho_relu_on_last)
        self.embedding_bias = bool(embedding_bias)
        self.phi = make_mlp(
            in_dim,
            phi_dims,
            apply_relu_to_last=self.phi_relu_on_last,
            bias=self.embedding_bias,
        )
        self.rho = make_mlp(
            phi_dims[-1],
            rho_dims,
            apply_relu_to_last=self.rho_relu_on_last,
            bias=self.embedding_bias,
        )

    def forward(self, x, mask):
        elem_emb = self.phi(x)
        if mask is None:
            mask = torch.ones(x.size(0), x.size(1), device=x.device, dtype=x.dtype)
        mask = mask.unsqueeze(-1)
        elem_emb = elem_emb * mask

        if self.aggregation == "sum":
            agg = elem_emb.sum(dim=1)
        elif self.aggregation == "mean":
            denom = torch.clamp(mask.sum(dim=1), min=1.0)
            agg = elem_emb.sum(dim=1) / denom
        elif self.aggregation == "max":
            masked = elem_emb.masked_fill(mask == 0, float("-inf"))
            agg = masked.max(dim=1).values
            agg = torch.where(torch.isfinite(agg), agg, torch.zeros_like(agg))
        else:
            raise ValueError(f"Unsupported aggregation: {self.aggregation}")

        return self.rho(agg)


class Neur2RODeepSet(nn.Module):
    def __init__(
        self,
        x_in_dim,
        xi_in_dim,
        phi_x_dims,
        rho_x_dims,
        phi_xi_dims,
        rho_xi_dims,
        value_dims,
        aggregation="sum",
        phi_relu_on_last=True,
        rho_relu_on_last=True,
        embedding_bias=True,
    ):
        super().__init__()
        self.phi_relu_on_last = bool(phi_relu_on_last)
        self.rho_relu_on_last = bool(rho_relu_on_last)
        self.embedding_bias = bool(embedding_bias)
        self.first_embed = SetEmbedder(
            x_in_dim,
            phi_x_dims,
            rho_x_dims,
            aggregation=aggregation,
            phi_relu_on_last=self.phi_relu_on_last,
            rho_relu_on_last=self.rho_relu_on_last,
            embedding_bias=self.embedding_bias,
        )
        self.scenario_embed = SetEmbedder(
            xi_in_dim,
            phi_xi_dims,
            rho_xi_dims,
            aggregation=aggregation,
            phi_relu_on_last=self.phi_relu_on_last,
            rho_relu_on_last=self.rho_relu_on_last,
            embedding_bias=self.embedding_bias,
        )

        value_layers = []
        last_dim = rho_x_dims[-1] + rho_xi_dims[-1]
        for hidden_dim in value_dims:
            value_layers.extend([nn.Linear(last_dim, hidden_dim), nn.ReLU()])
            last_dim = hidden_dim
        value_layers.append(nn.Linear(last_dim, 1))
        self.value_net = nn.Sequential(*value_layers)

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x_vars, xi_vars, x_mask=None, xi_mask=None):
        x_emb = self.first_embed(x_vars, x_mask)
        xi_emb = self.scenario_embed(xi_vars, xi_mask)
        return self.value_net(torch.cat([x_emb, xi_emb], dim=-1))


def normalize_nn_params(nn_params):
    return {key: [int(v) for v in nn_params[key]] for key in NN_PARAM_KEYS}


def nn_params_to_tag(nn_params):
    nnp = normalize_nn_params(nn_params)
    return (
        f"phi_x={nnp['phi_x_dims']} | rho_x={nnp['rho_x_dims']} | "
        f"phi_xi={nnp['phi_xi_dims']} | rho_xi={nnp['rho_xi_dims']} | "
        f"value={nnp['value_dims']}"
    )


def build_deepset_model(x_in_dim, xi_in_dim, nn_params, aggregation):
    nnp = normalize_nn_params(nn_params)
    return Neur2RODeepSet(
        x_in_dim=x_in_dim,
        xi_in_dim=xi_in_dim,
        phi_x_dims=nnp["phi_x_dims"],
        rho_x_dims=nnp["rho_x_dims"],
        phi_xi_dims=nnp["phi_xi_dims"],
        rho_xi_dims=nnp["rho_xi_dims"],
        value_dims=nnp["value_dims"],
        aggregation=aggregation,
        phi_relu_on_last=bool(nn_params.get("phi_relu_on_last", True)),
        rho_relu_on_last=bool(nn_params.get("rho_relu_on_last", True)),
        embedding_bias=bool(nn_params.get("embedding_bias", True)),
    )


def state_dict_is_compatible(model, state_dict):
    model_state = model.state_dict()
    model_keys = set(model_state.keys())
    incoming_keys = set(state_dict.keys())
    if model_keys != incoming_keys:
        missing = sorted(model_keys - incoming_keys)
        extra = sorted(incoming_keys - model_keys)
        reason_parts = []
        if missing:
            reason_parts.append(f"missing_keys={missing[:3]}")
        if extra:
            reason_parts.append(f"extra_keys={extra[:3]}")
        return False, "; ".join(reason_parts)

    for key, tensor in model_state.items():
        incoming = state_dict[key]
        if tuple(tensor.shape) != tuple(incoming.shape):
            return (
                False,
                f"shape_mismatch at {key}: expected {tuple(tensor.shape)} got {tuple(incoming.shape)}",
            )
    return True, ""


def maybe_load_warm_start(model, warm_start_state, logger=None, context=""):
    if warm_start_state is None:
        return False
    compatible, reason = state_dict_is_compatible(model, warm_start_state)
    if not compatible:
        context_msg = f" ({context})" if context else ""
        log_message(
            logger,
            f"Warm-start skipped{context_msg}: incompatible state dict ({reason}).",
            level="warning",
        )
        return False
    model.load_state_dict(warm_start_state)
    context_msg = f" ({context})" if context else ""
    log_message(logger, f"Warm-start loaded{context_msg}.")
    return True


def train(
    model,
    train_loader,
    val_loader,
    train_cfg,
    logger=None,
    log_every_n_batches=50,
    log_every_n_epochs=1,
):
    device = train_cfg["device"]
    model.to(device)

    train_params = train_cfg["training_params"]
    epochs = int(train_params["epochs"])
    learning_rate = float(train_params["learning_rate"])
    optimizer_name = str(train_params.get("optimizer", "adam")).lower()
    weight_decay = float(train_params.get("weight_decay", 0.0))
    grad_clip_norm = train_params.get("grad_clip_norm", None)
    if grad_clip_norm is not None:
        grad_clip_norm = float(grad_clip_norm)

    lr_stop_threshold = train_cfg.get("early_stop_lr_threshold", train_cfg.get("min_lr", None))
    if lr_stop_threshold is not None:
        lr_stop_threshold = float(lr_stop_threshold)

    early_stop_threshold = train_cfg.get("early_stop_loss_threshold", None)
    early_stop_monitor = str(train_cfg.get("early_stop_monitor", "train")).lower()
    if early_stop_monitor not in {"train", "val"}:
        raise ValueError("early_stop_monitor must be either 'train' or 'val'.")
    early_stop_patience = train_cfg.get("early_stop_patience_epochs", None)
    if early_stop_patience is not None:
        early_stop_patience = int(early_stop_patience)
    early_stop_min_delta = float(train_cfg.get("early_stop_min_delta", 0.0))

    loss_name = str(train_params.get("loss", "mse")).lower()
    huber_delta = float(train_params.get("huber_delta", 1.0))
    if loss_name == "mse":
        criterion = nn.MSELoss()
    elif loss_name in {"huber", "smooth_l1"}:
        criterion = nn.HuberLoss(delta=huber_delta)
    else:
        raise ValueError(f"Unsupported loss: {loss_name}")
    if optimizer_name == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=train_cfg["lr_reduce_factor"],
        patience=train_cfg["patience"],
        min_lr=train_cfg["min_lr"],
    )

    best_val_loss = float("inf")
    best_model = copy.deepcopy(model)
    train_losses = []
    val_losses = []
    best_monitored_loss = float("inf")
    epochs_without_improve = 0

    log_message(
        logger,
        (
            f"[Train] Starting training for {epochs} epochs | "
            f"train_batches={len(train_loader)} | val_batches={len(val_loader)}"
        ),
    )
    log_message(
        logger,
        (
            f"[Train] Loss: {loss_name}"
            f"{f'(delta={huber_delta:g})' if loss_name in {'huber', 'smooth_l1'} else ''} | "
            f"Optimizer: {optimizer_name} | "
            f"weight_decay={weight_decay:.3e} | grad_clip_norm={grad_clip_norm} | "
            "LR scheduler: ReduceLROnPlateau"
        ),
    )

    if lr_stop_threshold is not None:
        log_message(logger, f"[Train] LR-stop enabled | threshold={lr_stop_threshold:.3e}")

    if early_stop_threshold is not None:
        log_message(
            logger,
            (
                f"[Train] Early stopping enabled | monitor={early_stop_monitor} "
                f"| threshold={early_stop_threshold:.3e}"
            ),
        )
    if early_stop_patience is not None:
        log_message(
            logger,
            (
                f"[Train] Patience early-stop enabled | monitor={early_stop_monitor} "
                f"| patience_epochs={early_stop_patience} | min_delta={early_stop_min_delta:.3e}"
            ),
        )

    for epoch in range(1, epochs + 1):
        log_message(logger, f"[Train] Epoch {epoch}/{epochs} started")
        model.train()
        running_train_loss = 0.0
        for batch_idx, ((x_vars, xi_vars, x_mask, xi_mask), targets) in enumerate(
            train_loader, start=1
        ):
            x_vars = x_vars.to(device)
            xi_vars = xi_vars.to(device)
            x_mask = x_mask.to(device)
            xi_mask = xi_mask.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            preds = model(x_vars, xi_vars, x_mask, xi_mask)
            if preds.shape != targets.shape:
                raise RuntimeError(
                    "Regression prediction/target shape mismatch would broadcast MSE: "
                    f"predictions={tuple(preds.shape)} targets={tuple(targets.shape)}"
                )
            loss = criterion(preds, targets)
            loss.backward()
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()
            running_train_loss += loss.item()

            if (
                batch_idx == 1
                or batch_idx % max(log_every_n_batches, 1) == 0
                or batch_idx == len(train_loader)
            ):
                avg_batch_loss = running_train_loss / batch_idx
                log_message(
                    logger,
                    (
                        f"[Train] Epoch {epoch}/{epochs} batch {batch_idx}/{len(train_loader)} "
                        f"| running_avg_loss={avg_batch_loss:.8f}"
                    ),
                )

        epoch_train_loss = running_train_loss / max(len(train_loader), 1)
        train_losses.append(epoch_train_loss)

        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for batch_idx, ((x_vars, xi_vars, x_mask, xi_mask), targets) in enumerate(
                val_loader, start=1
            ):
                x_vars = x_vars.to(device)
                xi_vars = xi_vars.to(device)
                x_mask = x_mask.to(device)
                xi_mask = xi_mask.to(device)
                targets = targets.to(device)

                preds = model(x_vars, xi_vars, x_mask, xi_mask)
                if preds.shape != targets.shape:
                    raise RuntimeError(
                        "Regression prediction/target shape mismatch would broadcast MSE: "
                        f"predictions={tuple(preds.shape)} targets={tuple(targets.shape)}"
                    )
                loss = criterion(preds, targets)
                running_val_loss += loss.item()

                if (
                    batch_idx == 1
                    or batch_idx % max(log_every_n_batches, 1) == 0
                    or batch_idx == len(val_loader)
                ):
                    avg_val_batch_loss = running_val_loss / batch_idx
                    log_message(
                        logger,
                        (
                            f"[Val] Epoch {epoch}/{epochs} batch {batch_idx}/{len(val_loader)} "
                            f"| running_avg_loss={avg_val_batch_loss:.8f}"
                        ),
                    )

        epoch_val_loss = running_val_loss / max(len(val_loader), 1)
        val_losses.append(epoch_val_loss)
        scheduler.step(epoch_val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        if (
            epoch == 1
            or epoch == epochs
            or epoch % max(log_every_n_epochs, 1) == 0
        ):
            log_line = (
                f"Epoch {epoch}/{epochs} | Train Loss: {epoch_train_loss:.8f} | "
                f"Val Loss: {epoch_val_loss:.8f} | lr: {current_lr:.3e}"
            )
            log_message(logger, log_line)

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model = copy.deepcopy(model)

        monitored_loss = epoch_train_loss if early_stop_monitor == "train" else epoch_val_loss
        if monitored_loss + early_stop_min_delta < best_monitored_loss:
            best_monitored_loss = monitored_loss
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        if early_stop_threshold is not None:
            if monitored_loss <= early_stop_threshold:
                log_message(
                    logger,
                    (
                        f"[Train] Early stop triggered at epoch {epoch}: "
                        f"{early_stop_monitor}_loss={monitored_loss:.8f} <= "
                        f"{early_stop_threshold:.8f}"
                    ),
                )
                break

        if early_stop_patience is not None and epochs_without_improve >= early_stop_patience:
            log_message(
                logger,
                (
                    f"[Train] Early stop triggered at epoch {epoch}: "
                    f"no {early_stop_monitor} improvement for {epochs_without_improve} epochs "
                    f"(min_delta={early_stop_min_delta:.3e})."
                ),
            )
            break

        if lr_stop_threshold is not None and current_lr <= lr_stop_threshold:
            log_message(
                logger,
                (
                    f"[Train] Early stop triggered at epoch {epoch}: "
                    f"lr={current_lr:.3e} <= {lr_stop_threshold:.3e}"
                ),
            )
            break

    return model, best_model, train_losses, val_losses


def train_architecture_with_restarts(
    arch_name,
    nn_params,
    run_config,
    train_loader,
    val_loader,
    y_scaler,
    logger=None,
    num_restarts=1,
    seed_offset=0,
    warm_start_state=None,
):
    nnp = normalize_nn_params(nn_params)
    selection_cfg = run_config.get("architecture_selection", {})
    seed_stride = int(selection_cfg.get("trial_seed_stride", 10000))
    warm_start_first_trial = bool(selection_cfg.get("warm_start_first_trial", True))
    strict_determinism = bool(run_config.get("strict_determinism", True))
    num_restarts = max(int(num_restarts), 1)

    log_message(
        logger,
        (
            f"[ArchSearch] Training architecture '{arch_name}' with {num_restarts} restart(s). "
            f"Shape: {nn_params_to_tag(nnp)}"
        ),
    )

    best_result = None
    trial_summaries = []
    for restart_idx in range(num_restarts):
        trial_seed = int(run_config["seed"]) + int(seed_offset) + restart_idx * seed_stride
        set_seed(trial_seed, strict_determinism=strict_determinism)

        model = build_deepset_model(
            x_in_dim=run_config["nn_params"]["x_in_dim"],
            xi_in_dim=run_config["nn_params"]["xi_in_dim"],
            nn_params=nnp,
            aggregation=run_config["aggregation"],
        )

        warm_start_loaded = False
        if warm_start_state is not None and warm_start_first_trial and restart_idx == 0:
            warm_start_loaded = maybe_load_warm_start(
                model,
                warm_start_state,
                logger=logger,
                context=f"{arch_name}/restart_{restart_idx + 1}",
            )

        trained_model, best_model, train_losses, val_losses = train(
            model,
            train_loader,
            val_loader,
            run_config,
            logger=logger,
            log_every_n_batches=run_config["logging"]["log_every_n_batches"],
            log_every_n_epochs=run_config["logging"]["log_every_n_epochs"],
        )

        trial_best_train = float(min(train_losses))
        trial_best_val = float(min(val_losses))
        trial_final_train = float(train_losses[-1])
        trial_final_val = float(val_losses[-1])
        trial_summary = {
            "restart_index": int(restart_idx + 1),
            "trial_seed": int(trial_seed),
            "warm_start_loaded": bool(warm_start_loaded),
            "best_train_loss_scaled": trial_best_train,
            "best_test_loss_scaled": trial_best_val,
            "final_train_loss_scaled": trial_final_train,
            "final_test_loss_scaled": trial_final_val,
        }
        trial_summaries.append(trial_summary)

        log_message(
            logger,
            (
                f"[ArchSearch] {arch_name} restart {restart_idx + 1}/{num_restarts} "
                f"| best_val_scaled_mse={trial_best_val:.8f} "
                f"| final_val_scaled_mse={trial_final_val:.8f} "
                f"| seed={trial_seed}"
            ),
        )

        if best_result is None or trial_best_val < best_result["best_val_loss_scaled"]:
            train_metrics = evaluate_regression_metrics(
                best_model, train_loader, run_config["device"], y_scaler=y_scaler
            )
            val_metrics = evaluate_regression_metrics(
                best_model, val_loader, run_config["device"], y_scaler=y_scaler
            )
            best_result = {
                "arch_name": str(arch_name),
                "nn_params": copy.deepcopy(nnp),
                "best_trial_index": int(restart_idx + 1),
                "best_trial_seed": int(trial_seed),
                "best_train_loss_scaled": trial_best_train,
                "best_val_loss_scaled": trial_best_val,
                "final_train_loss_scaled": trial_final_train,
                "final_val_loss_scaled": trial_final_val,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "train_losses": [float(v) for v in train_losses],
                "val_losses": [float(v) for v in val_losses],
                "trained_state_dict": copy.deepcopy(trained_model.cpu().state_dict()),
                "best_state_dict": copy.deepcopy(best_model.cpu().state_dict()),
            }

        del model, trained_model, best_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if best_result is None:
        raise RuntimeError(f"Architecture training produced no result for '{arch_name}'.")

    best_result["trial_summaries"] = trial_summaries
    return best_result


def serialize_architecture_result(result):
    return {
        "arch_name": result["arch_name"],
        "nn_params": result["nn_params"],
        "best_trial_index": int(result["best_trial_index"]),
        "best_trial_seed": int(result["best_trial_seed"]),
        "best_train_loss_scaled": float(result["best_train_loss_scaled"]),
        "best_test_loss_scaled": float(result["best_val_loss_scaled"]),
        "final_train_loss_scaled": float(result["final_train_loss_scaled"]),
        "final_test_loss_scaled": float(result["final_val_loss_scaled"]),
        "train_errors": result["train_metrics"],
        "test_errors": result["val_metrics"],
        "trials": result.get("trial_summaries", []),
    }


def select_architecture_for_run(
    run_config,
    train_loader,
    val_loader,
    y_scaler,
    warm_start_state,
    logger=None,
):
    arch_cfg = run_config.get("architecture_selection", {})
    enabled = bool(arch_cfg.get("enabled", False))
    same_arch_restarts = int(arch_cfg.get("same_arch_restarts", 1))
    candidate_restarts = int(arch_cfg.get("candidate_restarts", 1))
    min_rel_gain = float(arch_cfg.get("min_relative_improvement_for_new_arch", 0.0))

    baseline = train_architecture_with_restarts(
        arch_name="current_architecture",
        nn_params=run_config["nn_params"],
        run_config=run_config,
        train_loader=train_loader,
        val_loader=val_loader,
        y_scaler=y_scaler,
        logger=logger,
        num_restarts=same_arch_restarts,
        seed_offset=0,
        warm_start_state=warm_start_state,
    )

    selected = baseline
    selected_requires_new_milp_hardcode = False
    decision_reason = (
        "Selected current architecture after stronger same-architecture training/restarts."
    )

    serialized_candidates = []
    raw_candidates = []
    if enabled:
        for idx, cand in enumerate(arch_cfg.get("candidates", []), start=1):
            cand_name = str(cand.get("name", f"candidate_{idx}"))
            cand_nnp = normalize_nn_params(cand["nn_params"])
            cand_result = train_architecture_with_restarts(
                arch_name=cand_name,
                nn_params=cand_nnp,
                run_config=run_config,
                train_loader=train_loader,
                val_loader=val_loader,
                y_scaler=y_scaler,
                logger=logger,
                num_restarts=candidate_restarts,
                seed_offset=idx * 1_000_000,
                warm_start_state=warm_start_state,
            )

            baseline_best = float(baseline["best_val_loss_scaled"])
            cand_best = float(cand_result["best_val_loss_scaled"])
            rel_gain = (baseline_best - cand_best) / max(abs(baseline_best), 1e-12)
            cand_result["relative_improvement_vs_same_arch"] = float(rel_gain)
            raw_candidates.append(cand_result)

            serialized = serialize_architecture_result(cand_result)
            serialized["relative_improvement_vs_same_arch"] = float(rel_gain)
            serialized_candidates.append(serialized)
            log_message(
                logger,
                (
                    f"[ArchSearch] Candidate '{cand_name}' relative gain vs current architecture: "
                    f"{rel_gain * 100:.3f}% (threshold {min_rel_gain * 100:.3f}%)"
                ),
            )

        if raw_candidates:
            best_candidate = min(raw_candidates, key=lambda r: r["best_val_loss_scaled"])
            if best_candidate["relative_improvement_vs_same_arch"] >= min_rel_gain:
                selected = best_candidate
                selected_requires_new_milp_hardcode = True
                decision_reason = (
                    f"Selected larger architecture '{best_candidate['arch_name']}' because "
                    f"it improved val MSE by "
                    f"{best_candidate['relative_improvement_vs_same_arch'] * 100:.3f}% "
                    f"(>= {min_rel_gain * 100:.3f}% threshold)."
                )
            else:
                decision_reason = (
                    "Kept current architecture; no larger candidate cleared the required "
                    "relative MSE improvement threshold."
                )

    summary = {
        "enabled": bool(enabled),
        "min_relative_improvement_for_new_arch": float(min_rel_gain),
        "baseline": serialize_architecture_result(baseline),
        "candidates": serialized_candidates,
        "selected_architecture_name": selected["arch_name"],
        "selected_requires_new_milp_hardcode": bool(selected_requires_new_milp_hardcode),
        "decision_reason": decision_reason,
    }
    log_message(logger, f"[ArchSearch] {decision_reason}")
    return selected, summary


def evaluate_regression_metrics(model, data_loader, device, y_scaler=None):
    model = model.to(device)
    model.eval()

    sum_sq_scaled = 0.0
    sum_abs_scaled = 0.0
    sum_sq_original = 0.0
    sum_abs_original = 0.0
    n_points = 0

    with torch.no_grad():
        for (x_vars, xi_vars, x_mask, xi_mask), targets in data_loader:
            preds = model(
                x_vars.to(device),
                xi_vars.to(device),
                x_mask.to(device),
                xi_mask.to(device),
            )
            y_pred_scaled = preds.detach().cpu().numpy().astype(np.float32)
            y_true_scaled = targets.detach().cpu().numpy().astype(np.float32)
            diff_scaled = y_pred_scaled - y_true_scaled

            sum_sq_scaled += float(np.square(diff_scaled).sum())
            sum_abs_scaled += float(np.abs(diff_scaled).sum())
            n_points += int(diff_scaled.size)

            if y_scaler is not None:
                y_pred = y_scaler.inverse_transform(y_pred_scaled)
                y_true = y_scaler.inverse_transform(y_true_scaled)
                diff_original = y_pred - y_true
                sum_sq_original += float(np.square(diff_original).sum())
                sum_abs_original += float(np.abs(diff_original).sum())

    if n_points == 0:
        return {
            "scaled_mse": float("nan"),
            "scaled_mae": float("nan"),
            "original_mse": float("nan"),
            "original_mae": float("nan"),
        }

    scaled_mse = sum_sq_scaled / n_points
    scaled_mae = sum_abs_scaled / n_points

    if y_scaler is None:
        return {
            "scaled_mse": scaled_mse,
            "scaled_mae": scaled_mae,
            "original_mse": float("nan"),
            "original_mae": float("nan"),
        }

    original_mse = sum_sq_original / n_points
    original_mae = sum_abs_original / n_points

    return {
        "scaled_mse": scaled_mse,
        "scaled_mae": scaled_mae,
        "original_mse": original_mse,
        "original_mae": original_mae,
    }


def verify_onnx_artifact(onnx_path, verify_runtime=False, logger=None):
    if importlib.util.find_spec("onnx") is None:
        log_message(
            logger,
            "ONNX verification skipped because python package 'onnx' is not installed.",
            level="warning",
        )
        return

    import onnx

    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)
    log_message(logger, f"ONNX checker validation passed: {onnx_path}")

    if verify_runtime:
        if importlib.util.find_spec("onnxruntime") is None:
            log_message(
                logger,
                "ONNX Runtime verification skipped because 'onnxruntime' is not installed.",
                level="warning",
            )
            return

        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        sess = ort.InferenceSession(onnx_path, providers=providers)
        input_names = {i.name for i in sess.get_inputs()}
        expected_inputs = {"x_vars", "xi_vars", "x_mask", "xi_mask"}
        missing = expected_inputs - input_names
        if missing:
            raise RuntimeError(
                f"ONNX Runtime loaded model but expected inputs missing: {sorted(missing)}"
            )
        log_message(logger, f"ONNX Runtime load check passed with providers={providers}.")


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_onnx_io_spec(
    exp_dir, config_dict, used_exporter, used_opset_version, used_export_device, onnx_path
):
    io_spec = {
        "format": "ONNX",
        "used_exporter": used_exporter,
        "opset_version": int(used_opset_version),
        "device_used_for_export": str(used_export_device),
        "input_order": ["x_vars", "xi_vars", "x_mask", "xi_mask"],
        "output_order": ["output"],
        "input_descriptions": {
            "x_vars": "[batch_size, num_x_items, x_in_dim] float32",
            "xi_vars": "[batch_size, num_xi_items, xi_in_dim] float32",
            "x_mask": "[batch_size, num_x_items] float32",
            "xi_mask": "[batch_size, num_xi_items] float32",
        },
        "output_descriptions": {
            "output": "[batch_size, 1] float32",
        },
        "feature_order": {
            "x_vars": X_INPUT_FEATURE_ORDER,
            "xi_vars": XI_INPUT_FEATURE_ORDER,
        },
        "export_timestamp": datetime.now().isoformat(),
        "torch_version": torch.__version__,
        "onnx_sha256": file_sha256(onnx_path),
    }
    spec_path = os.path.join(exp_dir, "onnx_io_spec.json")
    with open(spec_path, "w", encoding="utf-8") as f:
        json.dump(io_spec, f, indent=4)


def save_artifacts(
    model,
    best_model,
    train_losses,
    val_losses,
    metrics_dict,
    config_dict,
    exp_dir,
    max_items,
    logger=None,
):
    serializable_cfg = copy.deepcopy(config_dict)
    serializable_cfg["device"] = str(serializable_cfg["device"])
    cfg_path = os.path.join(exp_dir, "config.json")
    arch_path = os.path.join(exp_dir, "model_architecture.txt")
    metrics_path = os.path.join(exp_dir, "metrics.json")
    train_losses_path = os.path.join(exp_dir, "train_losses.npy")
    val_losses_path = os.path.join(exp_dir, "val_losses.npy")
    model_path = os.path.join(exp_dir, "model.pth")
    best_model_path = os.path.join(exp_dir, "best_model.pth")

    for path in (
        cfg_path,
        arch_path,
        metrics_path,
        train_losses_path,
        val_losses_path,
        model_path,
        best_model_path,
    ):
        backup_if_exists(path, logger=logger)

    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(serializable_cfg, f, indent=4)
    with open(arch_path, "w", encoding="utf-8") as f:
        f.write(str(best_model))
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=4)

    np.save(train_losses_path, np.asarray(train_losses))
    np.save(val_losses_path, np.asarray(val_losses))

    torch.save(model.state_dict(), model_path)
    torch.save(best_model.state_dict(), best_model_path)

    if not config_dict.get("export_onnx", True):
        log_message(logger, "ONNX export disabled by config (export_onnx=False).")
        return

    model_device = config_dict["device"]
    export_device_mode = str(config_dict.get("onnx_export_device", "cpu")).lower()
    export_device = torch.device("cpu") if export_device_mode == "cpu" else model_device

    export_model = copy.deepcopy(best_model).to(export_device)
    export_model.eval()
    dummy_x = torch.randn(1, max_items, config_dict["nn_params"]["x_in_dim"], device=export_device)
    dummy_xi = torch.randn(1, max_items, config_dict["nn_params"]["xi_in_dim"], device=export_device)
    dummy_x_mask = torch.ones(1, max_items, device=export_device)
    dummy_xi_mask = torch.ones(1, max_items, device=export_device)
    onnx_path = os.path.join(exp_dir, "model.onnx")
    onnx_spec_path = os.path.join(exp_dir, "onnx_io_spec.json")
    onnx_tmp_path = os.path.join(exp_dir, "model_tmp_export.onnx")

    onnx_exporter_mode = str(config_dict.get("onnx_exporter", "legacy")).lower()
    onnx_opset_version = int(config_dict.get("onnx_opset_version", 18))
    onnx_dynamic_shapes = bool(config_dict.get("onnx_dynamic_shapes", True))
    onnx_verify = bool(config_dict.get("onnx_verify", True))
    onnx_verify_runtime = bool(config_dict.get("onnx_verify_runtime", False))

    try:
        has_onnx = importlib.util.find_spec("onnx") is not None
        has_onnxscript = importlib.util.find_spec("onnxscript") is not None
        requested_exporter = onnx_exporter_mode
        if requested_exporter == "auto":
            requested_exporter = "dynamo" if (has_onnx and has_onnxscript) else "legacy"
        if requested_exporter == "dynamo" and (not has_onnx or not has_onnxscript):
            log_message(
                logger,
                "Requested dynamo ONNX export but onnx/onnxscript is unavailable; falling back to legacy.",
                level="warning",
            )
            requested_exporter = "legacy"

        export_kwargs_base = dict(
            input_names=["x_vars", "xi_vars", "x_mask", "xi_mask"],
            output_names=["output"],
            opset_version=onnx_opset_version,
            do_constant_folding=True,
        )
        dynamic_axes = {
            "x_vars": {0: "batch_size", 1: "num_x_items"},
            "xi_vars": {0: "batch_size", 1: "num_xi_items"},
            "x_mask": {0: "batch_size", 1: "num_x_items"},
            "xi_mask": {0: "batch_size", 1: "num_xi_items"},
            "output": {0: "batch_size"},
        }

        def export_legacy(out_path):
            kwargs = dict(export_kwargs_base)
            if onnx_dynamic_shapes:
                kwargs["dynamic_axes"] = dynamic_axes
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message="You are using the legacy TorchScript-based ONNX export.*",
                    category=DeprecationWarning,
                )
                try:
                    torch.onnx.export(
                        export_model,
                        (dummy_x, dummy_xi, dummy_x_mask, dummy_xi_mask),
                        out_path,
                        dynamo=False,
                        **kwargs,
                    )
                except TypeError:
                    torch.onnx.export(
                        export_model,
                        (dummy_x, dummy_xi, dummy_x_mask, dummy_xi_mask),
                        out_path,
                        **kwargs,
                    )

        def export_dynamo(out_path):
            kwargs = dict(export_kwargs_base)
            if onnx_dynamic_shapes:
                try:
                    batch_dim = torch.export.Dim("batch_size")
                    x_len_dim = torch.export.Dim("num_x_items")
                    xi_len_dim = torch.export.Dim("num_xi_items")
                    kwargs["dynamic_shapes"] = {
                        "x_vars": {0: batch_dim, 1: x_len_dim},
                        "xi_vars": {0: batch_dim, 1: xi_len_dim},
                        "x_mask": {0: batch_dim, 1: x_len_dim},
                        "xi_mask": {0: batch_dim, 1: xi_len_dim},
                    }
                except Exception as exc:
                    log_message(
                        logger,
                        f"Could not set dynamic_shapes for dynamo exporter; exporting with static shapes. Reason: {exc}",
                        level="warning",
                    )
            torch.onnx.export(
                export_model,
                (dummy_x, dummy_xi, dummy_x_mask, dummy_xi_mask),
                out_path,
                dynamo=True,
                **kwargs,
            )

        with torch.no_grad():
            if requested_exporter == "dynamo":
                try:
                    export_dynamo(onnx_tmp_path)
                    used_exporter = "dynamo"
                except Exception as exc:
                    log_message(
                        logger,
                        f"dynamo ONNX export failed; falling back to legacy exporter. Reason: {exc}",
                        level="warning",
                    )
                    export_legacy(onnx_tmp_path)
                    used_exporter = "legacy_fallback_after_dynamo_failure"
            else:
                export_legacy(onnx_tmp_path)
                used_exporter = "legacy"

        if onnx_verify:
            verify_onnx_artifact(
                onnx_tmp_path,
                verify_runtime=onnx_verify_runtime,
                logger=logger,
            )

        backup_if_exists(onnx_path, logger=logger)
        backup_if_exists(onnx_spec_path, logger=logger)
        os.replace(onnx_tmp_path, onnx_path)
        save_onnx_io_spec(
            exp_dir=exp_dir,
            config_dict=config_dict,
            used_exporter=used_exporter,
            used_opset_version=onnx_opset_version,
            used_export_device=export_device,
            onnx_path=onnx_path,
        )
        log_message(
            logger,
            (
                f"ONNX model saved to {onnx_path} | exporter={used_exporter} | "
                f"opset={onnx_opset_version} | verified={onnx_verify}"
            ),
        )
    except ModuleNotFoundError as exc:
        log_message(
            logger,
            f"ONNX export skipped due to missing dependency: {exc}. Install with: pip install onnx onnxscript",
            level="warning",
        )
    except Exception as exc:
        log_message(logger, f"ONNX export skipped due to error: {exc}", level="warning")
    finally:
        if os.path.exists(onnx_tmp_path):
            try:
                os.remove(onnx_tmp_path)
            except Exception:
                pass


def plot_losses(train_losses, val_losses, exp_dir, logger=None):
    if plt is None:
        log_message(
            logger,
            "matplotlib is not installed; skipping loss plot generation.",
            level="warning",
        )
        return

    eps = 1e-12
    plt.figure(figsize=(8, 5))
    plt.plot(np.log(np.maximum(train_losses, eps)), label="Train Loss (log)")
    plt.plot(np.log(np.maximum(val_losses, eps)), label="Val Loss (log)")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss (log)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    log_plot_path = os.path.join(exp_dir, "training_validation_log_loss_deepset.png")
    backup_if_exists(log_plot_path, logger=logger)
    plt.savefig(log_plot_path, dpi=500)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    raw_plot_path = os.path.join(exp_dir, "training_validation_loss_deepset.png")
    backup_if_exists(raw_plot_path, logger=logger)
    plt.savefig(raw_plot_path, dpi=500)
    plt.close()


def save_scaler(obj, path, logger=None):
    backup_if_exists(path, logger=logger)
    if joblib is not None:
        joblib.dump(obj, path)
    else:
        with open(path, "wb") as f:
            pickle.dump(obj, f)


def main():
    runtime_args = parse_runtime_args()
    apply_runtime_overrides(config, runtime_args)

    validate_config(config)
    set_seed(config["seed"], strict_determinism=bool(config.get("strict_determinism", True)))
    if not os.path.isdir(config["data_root"]):
        raise FileNotFoundError(f"Data root not found: {config['data_root']}")
    experiment_root = build_unique_experiment_root(
        experiment_group=config.get("experiment_group", "deepset_all_sizes"),
        run_tag=config.get("run_tag", None),
    )

    master_logger, master_log_path = setup_logger(experiment_root, run_label="master")
    log_message(master_logger, f"Master log file: {master_log_path}")
    log_message(master_logger, f"Experiment root: {experiment_root}")
    log_message(master_logger, f"Runtime profile: {runtime_args.profile}")
    log_message(master_logger, f"Using device: {config['device']}")
    log_message(master_logger, f"Strict determinism enabled: {bool(config.get('strict_determinism', True))}")
    log_message(
        master_logger,
        (
            f"ONNX export policy: enabled={config.get('export_onnx', True)}, "
            f"exporter={config.get('onnx_exporter', 'legacy')}, "
            f"opset={config.get('onnx_opset_version', 18)}, "
            f"verify={config.get('onnx_verify', True)}, "
            f"runtime_verify={config.get('onnx_verify_runtime', False)}, "
            f"export_device={config.get('onnx_export_device', 'cpu')}"
        ),
    )
    arch_sel = config.get("architecture_selection", {})
    log_message(
        master_logger,
        (
            f"Architecture selection: enabled={bool(arch_sel.get('enabled', False))}, "
            f"same_arch_restarts={arch_sel.get('same_arch_restarts', 1)}, "
            f"candidate_restarts={arch_sel.get('candidate_restarts', 1)}, "
            f"min_relative_gain_for_new_arch={arch_sel.get('min_relative_improvement_for_new_arch', 0.0)}"
        ),
    )
    log_message(
        master_logger,
        f"Uncertainty row filter: {config.get('uncertainty_set_filter', {})}",
    )
    log_message(master_logger, f"Training target column: {config.get('target_column', 'second_stage_obj')}")
    log_message(master_logger, f"Train/val split strategy: {config.get('split_strategy', 'row')}")

    train_fraction = get_train_fraction(config["split_ratio"])
    selected_categories = resolve_categories(config["data_root"], config["categories"])
    log_message(
        master_logger,
        f"Using data root: {config['data_root']}\n"
        f"Categories: {selected_categories}\n"
        f"Train/val split ratio requested: {config['split_ratio']['train']}:{config['split_ratio']['val']} "
        f"(train fraction={train_fraction:.6f})"
    )
    log_message(master_logger, f"x input feature order: {X_INPUT_FEATURE_ORDER}")
    log_message(master_logger, f"xi input feature order: {XI_INPUT_FEATURE_ORDER}")

    run_summaries = []
    warm_start_state = None

    for instance_size in config["instance_sizes"]:
        run_dir = os.path.join(experiment_root, f"size_{instance_size}")
        os.makedirs(run_dir, exist_ok=True)
        run_logger, run_log_path = setup_logger(run_dir, run_label=f"size_{instance_size}")
        log_message(master_logger, f"Starting size {instance_size}. Log file: {run_log_path}")
        log_message(run_logger, f"Starting run for instance size {instance_size}")

        x_samples = xi_samples = targets = sample_sizes = group_ids = None
        train_loader = val_loader = None
        model = best_model = trained_model = None

        try:
            if config["use_binary_cache"]:
                (
                    x_samples,
                    xi_samples,
                    targets,
                    sample_sizes,
                    group_ids,
                    dropped_rows,
                    total_rows,
                    rows_per_size,
                    cache_stats,
                ) = load_instance_size_samples_with_cache(
                    data_root=config["data_root"],
                    categories=selected_categories,
                    instance_size=instance_size,
                    max_samples_per_size=config["max_samples_per_size"],
                    seed=config["seed"],
                    logger=run_logger,
                    log_every_n_files=config["logging"]["log_every_n_files"],
                    csv_chunk_rows=config["csv_chunk_rows"],
                    rebuild_cache=config["rebuild_binary_cache"],
                    validate_cache=config["validate_binary_cache"],
                )
            else:
                csv_files = collect_csv_files(
                    data_root=config["data_root"],
                    categories=selected_categories,
                    instance_sizes=[instance_size],
                )
                if not csv_files:
                    message = f"No CSV files found for instance size {instance_size}. Skipping."
                    log_message(run_logger, message, level="warning")
                    log_message(master_logger, message, level="warning")
                    run_summaries.append({"instance_size": instance_size, "status": "skipped_no_data"})
                    continue

                log_message(run_logger, f"Found {len(csv_files)} csv files for size {instance_size}.")
                (
                    x_samples,
                    xi_samples,
                    targets,
                    sample_sizes,
                    group_ids,
                    dropped_rows,
                    total_rows,
                    rows_per_size,
                ) = load_multisize_samples(
                    csv_files,
                    max_samples_per_size=config["max_samples_per_size"],
                    seed=config["seed"],
                    logger=run_logger,
                    log_every_n_files=config["logging"]["log_every_n_files"],
                    csv_chunk_rows=config["csv_chunk_rows"],
                )
                cache_stats = {
                    "size_dirs": 0,
                    "csv_files": len(csv_files),
                    "cache_hits": 0,
                    "cache_misses": 0,
                }

            if len(x_samples) == 0:
                message = f"No valid samples were loaded for instance size {instance_size}. Skipping."
                log_message(run_logger, message, level="warning")
                log_message(master_logger, message, level="warning")
                run_summaries.append({"instance_size": instance_size, "status": "skipped_no_data"})
                continue

            log_message(
                run_logger,
                (
                    f"[Cache] size_dirs={cache_stats['size_dirs']} | csv_files={cache_stats['csv_files']} "
                    f"| cache_hits={cache_stats['cache_hits']} | cache_misses={cache_stats['cache_misses']}"
                ),
            )

            loaded_per_size = dict(sorted(Counter(sample_sizes).items()))
            log_message(run_logger, f"Total data size (rows across CSV files): {total_rows}")
            if rows_per_size:
                log_message(run_logger, f"Rows per instance size: {rows_per_size}")
            log_message(run_logger, f"Loaded valid samples: {len(x_samples)}")
            log_message(run_logger, f"Dropped malformed rows: {dropped_rows}")
            log_message(run_logger, f"Loaded samples per instance size: {loaded_per_size}")
            raw_mem_mb = estimate_sample_memory_mb(x_samples, xi_samples, targets)
            log_message(run_logger, f"Approx RAM for loaded raw samples: {raw_mem_mb:.2f} MB")
            log_message(
                run_logger,
                f"Output {config.get('target_column', 'second_stage_obj')} stats per instance size (before scaling):",
            )
            output_stats_by_size = compute_target_stats_by_size(sample_sizes, targets)
            for n_items, stats in output_stats_by_size.items():
                log_message(
                    run_logger,
                    f"size {n_items}: count={stats['count']} | range=[{stats['min']:.6f}, {stats['max']:.6f}] "
                    f"| mean={stats['mean']:.6f} | variance={stats['variance']:.6f}",
                )

            train_idx, val_idx = split_train_val_indices(
                sample_sizes=sample_sizes,
                group_ids=group_ids,
                train_ratio=train_fraction,
                seed=config["seed"],
                split_strategy=config.get("split_strategy", "row"),
            )
            if len(train_idx) == 0 or len(val_idx) == 0:
                raise RuntimeError("Train/validation split failed; check split_ratio and data volume.")

            train_size_counts = dict(sorted(Counter(sample_sizes[i] for i in train_idx).items()))
            val_size_counts = dict(sorted(Counter(sample_sizes[i] for i in val_idx).items()))
            train_group_count = len({group_ids[i] for i in train_idx})
            val_group_count = len({group_ids[i] for i in val_idx})
            overlap_group_count = len(
                {group_ids[i] for i in train_idx}.intersection({group_ids[i] for i in val_idx})
            )
            log_message(run_logger, f"Train samples: {len(train_idx)} | Val samples: {len(val_idx)}")
            log_message(run_logger, f"Train split per instance size: {train_size_counts}")
            log_message(run_logger, f"Val split per instance size: {val_size_counts}")
            log_message(
                run_logger,
                (
                    f"Train groups: {train_group_count} | Val groups: {val_group_count} "
                    f"| Overlap groups: {overlap_group_count}"
                ),
            )

            x_scaler = OnlineMinMaxScaler().fit((x_samples[i] for i in train_idx))
            xi_scaler = OnlineMinMaxScaler().fit((xi_samples[i] for i in train_idx))
            y_scaler = OnlineMinMaxScaler().fit([targets[train_idx]])
            x_binary_feature_idxs = [
                i for i, feat_name in enumerate(X_INPUT_FEATURE_ORDER) if feat_name in BINARY_X_FEATURES
            ]
            if x_binary_feature_idxs:
                log_message(
                    run_logger,
                    f"Skipping normalization for binary x features at columns: {x_binary_feature_idxs} "
                    f"({[X_INPUT_FEATURE_ORDER[i] for i in x_binary_feature_idxs]})",
                )

            log_message(run_logger, "Scaling features once in-place (memory-efficient path)...")
            scale_samples_in_place(x_samples, x_scaler, preserve_cols=x_binary_feature_idxs)
            scale_samples_in_place(xi_samples, xi_scaler)
            targets_scaled = y_scaler.transform(targets)
            scaled_mem_mb = estimate_sample_memory_mb(x_samples, xi_samples, targets_scaled)
            log_message(run_logger, f"Approx RAM for scaled samples: {scaled_mem_mb:.2f} MB")

            save_scaler(x_scaler, os.path.join(run_dir, "x_set_scaler.pkl"), logger=run_logger)
            save_scaler(xi_scaler, os.path.join(run_dir, "xi_set_scaler.pkl"), logger=run_logger)
            save_scaler(y_scaler, os.path.join(run_dir, "output_scaler.pkl"), logger=run_logger)

            train_dataset = DeepSetKnapsackDataset(x_samples, xi_samples, targets_scaled, train_idx)
            val_dataset = DeepSetKnapsackDataset(x_samples, xi_samples, targets_scaled, val_idx)
            loader_rng = torch.Generator()
            loader_rng.manual_seed(int(config["seed"]) + int(instance_size))
            train_loader = DataLoader(
                train_dataset,
                batch_size=config["training_params"]["batch_size"],
                shuffle=True,
                collate_fn=collate_deepset_batch,
                generator=loader_rng,
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=config["training_params"]["batch_size"],
                shuffle=False,
                collate_fn=collate_deepset_batch,
            )

            x_in_dim = x_samples[0].shape[1]
            xi_in_dim = xi_samples[0].shape[1]
            max_items = max(sample_sizes)

            run_config = copy.deepcopy(config)
            run_config["nn_params"]["x_in_dim"] = x_in_dim
            run_config["nn_params"]["xi_in_dim"] = xi_in_dim
            run_config["nn_params"]["max_items"] = max_items
            run_config["instance_size"] = instance_size
            run_config["artifact_dir"] = run_dir

            selected_result, architecture_selection_summary = select_architecture_for_run(
                run_config=run_config,
                train_loader=train_loader,
                val_loader=val_loader,
                y_scaler=y_scaler,
                warm_start_state=warm_start_state if config["sequential_warm_start"] else None,
                logger=run_logger,
            )
            selected_nn_params = copy.deepcopy(selected_result["nn_params"])
            selected_nn_params["x_in_dim"] = x_in_dim
            selected_nn_params["xi_in_dim"] = xi_in_dim
            selected_nn_params["max_items"] = max_items
            run_config["nn_params"] = selected_nn_params
            run_config["selected_architecture"] = {
                "name": selected_result["arch_name"],
                "requires_new_milp_hardcode": bool(
                    architecture_selection_summary["selected_requires_new_milp_hardcode"]
                ),
            }

            trained_model = build_deepset_model(
                x_in_dim=x_in_dim,
                xi_in_dim=xi_in_dim,
                nn_params=selected_nn_params,
                aggregation=run_config["aggregation"],
            )
            trained_model.load_state_dict(selected_result["trained_state_dict"])
            best_model = build_deepset_model(
                x_in_dim=x_in_dim,
                xi_in_dim=xi_in_dim,
                nn_params=selected_nn_params,
                aggregation=run_config["aggregation"],
            )
            best_model.load_state_dict(selected_result["best_state_dict"])
            train_losses = selected_result["train_losses"]
            val_losses = selected_result["val_losses"]
            train_metrics = selected_result["train_metrics"]
            val_metrics = selected_result["val_metrics"]

            metrics = {
                "instance_size": instance_size,
                "rows_seen": int(total_rows),
                "dropped_rows": int(dropped_rows),
                "train_samples": int(len(train_idx)),
                "test_samples": int(len(val_idx)),
                "selected_architecture": selected_result["arch_name"],
                "selected_requires_new_milp_hardcode": bool(
                    architecture_selection_summary["selected_requires_new_milp_hardcode"]
                ),
                "best_train_loss_scaled": float(selected_result["best_train_loss_scaled"]),
                "best_test_loss_scaled": float(selected_result["best_val_loss_scaled"]),
                "final_train_loss_scaled": float(selected_result["final_train_loss_scaled"]),
                "final_test_loss_scaled": float(selected_result["final_val_loss_scaled"]),
                "train_errors": train_metrics,
                "test_errors": val_metrics,
                "architecture_selection": architecture_selection_summary,
            }
            with open(
                os.path.join(run_dir, "architecture_selection_summary.json"), "w", encoding="utf-8"
            ) as f:
                json.dump(architecture_selection_summary, f, indent=4)
            log_message(run_logger, f"Train errors: {train_metrics}")
            log_message(run_logger, f"Test errors: {val_metrics}")

            save_artifacts(
                model=trained_model,
                best_model=best_model,
                train_losses=train_losses,
                val_losses=val_losses,
                metrics_dict=metrics,
                config_dict=run_config,
                exp_dir=run_dir,
                max_items=max_items,
                logger=run_logger,
            )
            plot_losses(train_losses, val_losses, run_dir, logger=run_logger)

            if config["sequential_warm_start"]:
                warm_start_state = copy.deepcopy(best_model.cpu().state_dict())

            run_summaries.append(
                {
                    "instance_size": instance_size,
                    "status": "completed",
                    "artifact_dir": run_dir,
                    "metrics": metrics,
                }
            )
            log_message(run_logger, f"Completed run for instance size {instance_size}.")
            log_message(master_logger, f"Completed size {instance_size}. Artifacts: {run_dir}")

        except Exception as exc:
            log_message(run_logger, f"Run failed for size {instance_size}: {exc}", level="error")
            run_logger.exception("Stack trace for failure:")
            run_summaries.append(
                {"instance_size": instance_size, "status": "failed", "error": str(exc)}
            )
            log_message(master_logger, f"Failed size {instance_size}: {exc}", level="error")

        finally:
            del x_samples, xi_samples, targets, sample_sizes, group_ids, train_loader, val_loader
            del model, best_model, trained_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            close_logger(run_logger)

    summary_path = os.path.join(experiment_root, "run_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(run_summaries, f, indent=4)
    log_message(master_logger, f"Saved run summary to: {summary_path}")
    log_message(master_logger, f"All runs completed. Root artifacts folder: {experiment_root}")
    close_logger(master_logger)


if __name__ == "__main__":
    main()
