import glob
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
import uproot
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger

from dataloader import get_dataloader
from model import ABCDLightningModule

MISSING_VALUE = -999.0

def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_paths(base, paths):
    if isinstance(paths, str):
        paths = [paths]
    resolved = []
    for p in paths:
        full = os.path.expanduser(os.path.join(base, p) if base else p)
        matches = sorted(glob.glob(full))
        if matches:
            resolved.extend(matches)
        else:
            resolved.append(full)
    return resolved

def parse_training_features(training_features_cfg):
    training_features = []
    feature_transforms = {}

    for feat in training_features_cfg:
        if isinstance(feat, dict):
            for name, tf in feat.items():
                training_features.append(name)
                feature_transforms[name] = tf
        else:
            training_features.append(feat)
            feature_transforms[feat] = "none"

    return training_features, feature_transforms


def _extract_expression_variables(expression):
    tokens = re.findall(r"(?<!\.)\b[A-Za-z_][A-Za-z0-9_]*\b", expression)
    excluded = {"np", "abs", "and", "or", "not", "True", "False"}
    return [tok for tok in tokens if tok not in excluded]


def _normalize_derived_vars_cfg(derived_vars_cfg):
    if derived_vars_cfg is None:
        return {}
    if isinstance(derived_vars_cfg, dict):
        return dict(derived_vars_cfg)
    if isinstance(derived_vars_cfg, list):
        normalized = {}
        for item in derived_vars_cfg:
            if not isinstance(item, dict):
                raise ValueError("Each item in 'derived_vars' list must be a mapping of 'new_var: expression'.")
            for key, value in item.items():
                normalized[key] = value
        return normalized
    raise ValueError("'derived_vars' must be either a mapping or a list of single-item mappings.")


def _collect_derived_input_vars(derived_vars_cfg):
    derived_vars_cfg = _normalize_derived_vars_cfg(derived_vars_cfg)

    derived_names = set(derived_vars_cfg.keys())
    needed = []
    for expr in derived_vars_cfg.values():
        if not isinstance(expr, str):
            continue
        for var in _extract_expression_variables(expr):
            if var not in derived_names:
                needed.append(var)
    return list(dict.fromkeys(needed))


def apply_derived_vars(data, derived_vars_cfg):
    derived_vars_cfg = _normalize_derived_vars_cfg(derived_vars_cfg)
    if not derived_vars_cfg:
        return data

    out = {k: np.asarray(v).copy() for k, v in data.items()}
    n_events = _data_length(out)

    for new_var, expression in derived_vars_cfg.items():
        if not isinstance(expression, str):
            raise ValueError(f"derived_vars['{new_var}'] must be a string expression")

        local_dict = {k: np.asarray(v) for k, v in out.items()}
        try:
            values = np.asarray(eval(expression, {"__builtins__": {}, "np": np, "abs": np.abs}, local_dict))
        except NameError as exc:
            raise ValueError(
                f"Failed to evaluate derived var '{new_var}': missing variable in expression '{expression}'"
            ) from exc
        except Exception as exc:
            raise ValueError(
                f"Failed to evaluate derived var '{new_var}' with expression '{expression}': {exc}"
            ) from exc

        if values.ndim == 0:
            values = np.full(n_events, values.item())

        if len(values) != n_events:
            raise ValueError(
                f"Derived var '{new_var}' has length {len(values)} but expected {n_events}"
            )

        out[new_var] = values
        logging.info("Computed derived var '%s' from config expression", new_var)

    return out

def _read_root_frame(path, branches, dataset_idx):
    with uproot.open(path) as root_file:
        arrays = root_file["Events"].arrays(branches, library="np")

    columns = {}
    n_events = None
    for branch in branches:
        if branch not in arrays:
            continue

        values = np.asarray(arrays[branch])

        if values.ndim == 1 and values.dtype != object:
            clean_values = values
        else:
            flat_values = [_flatten_awkward_cell(v) for v in values]
            clean_values = np.asarray(flat_values)

        if n_events is None:
            n_events = len(clean_values)
        else:
            n_events = min(n_events, len(clean_values))

        columns[branch] = clean_values

    if n_events is None or n_events == 0:
        return {"dataset_idx": np.array([], dtype=np.int32)}

    trimmed = {name: np.asarray(vals)[:n_events] for name, vals in columns.items()}
    trimmed["dataset_idx"] = np.full(n_events, dataset_idx, dtype=np.int32)
    return trimmed


def _flatten_awkward_cell(value):
    if np.isscalar(value):
        return value
    return value[0] if len(value) > 0 else MISSING_VALUE


def _data_length(data):
    if not data:
        return 0
    first_key = next(iter(data))
    return len(data[first_key])


def _apply_mask(data, mask):
    return {k: np.asarray(v)[mask] for k, v in data.items()}


def _concat_chunks(chunks):
    if not chunks:
        return {}

    all_keys = set()
    for chunk in chunks:
        all_keys.update(chunk.keys())

    combined = {}
    for key in all_keys:
        arrays = [np.asarray(chunk[key]) for chunk in chunks if key in chunk]
        combined[key] = np.concatenate(arrays) if arrays else np.array([])
    return combined


def _evaluate_preselection_mask(data, expression):
    local_dict = {k: np.asarray(v) for k, v in data.items()}
    return np.asarray(eval(expression, {"__builtins__": {}, "np": np}, local_dict), dtype=bool)


def _safe_minmax_scale(values, valid_mask):
    scaled = np.zeros_like(values, dtype=np.float64)
    scaler = MinMaxScaler()
    scaled[valid_mask] = scaler.fit_transform(values[valid_mask].reshape(-1, 1)).ravel()
    return scaled


def load_data(paths, features, extra_vars, num_workers=1):
    branches = list(dict.fromkeys(features + extra_vars))

    indexed_paths = list(enumerate(paths))
    chunks = [None] * len(indexed_paths)

    if num_workers > 1 and len(indexed_paths) > 1:
        max_workers = min(num_workers, len(indexed_paths))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_read_root_frame, path, branches, idx): idx
                for idx, path in indexed_paths
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Loading ROOT files"):
                idx = futures[future]
                chunks[idx] = future.result()
    else:
        for idx, path in tqdm(indexed_paths, total=len(indexed_paths), desc="Loading ROOT files"):
            chunks[idx] = _read_root_frame(path, branches, idx)

    chunks = [chunk for chunk in chunks if chunk is not None]

    data = _concat_chunks(chunks)
    logging.info("Loaded %d events from %d files.", _data_length(data), len(paths))
    if "weight" in data:
        data = _apply_mask(data, np.asarray(data["weight"]) > 0)

    return data


def preprocess_data(data, training_features, feature_transforms, constraint_var):
    out = {k: np.asarray(v).copy() for k, v in data.items()}
    cols_to_clean = list(dict.fromkeys(training_features + [constraint_var]))
    present_cols = [col for col in cols_to_clean if col in out]

    for col in present_cols:
        arr = np.asarray(out[col])
        if arr.dtype == object:
            arr = np.asarray([_flatten_awkward_cell(v) for v in arr], dtype=np.float64)
        else:
            arr = arr.astype(np.float64, copy=False)
        arr = np.where(np.isfinite(arr), arr, np.nan)
        out[col] = np.nan_to_num(arr, nan=MISSING_VALUE, posinf=MISSING_VALUE, neginf=MISSING_VALUE)

    for feat in training_features:
        feat_arr = np.asarray(out[feat], dtype=np.float64)
        valid = (feat_arr != MISSING_VALUE) & np.isfinite(feat_arr)

        transform = feature_transforms.get(feat, "none")
        if transform == "log":
            positive = valid & (feat_arr > 0)
            feat_arr[valid & ~positive] = MISSING_VALUE
            valid = positive

        if transform == "log":
            feat_arr[valid] = np.log(feat_arr[valid])

        out[feat] = _safe_minmax_scale(feat_arr, valid)

    if constraint_var not in training_features:
        constraint_arr = np.asarray(out[constraint_var], dtype=np.float64)
        valid_constraint = constraint_arr != MISSING_VALUE
        out[constraint_var] = _safe_minmax_scale(constraint_arr, valid_constraint)

    return out

def normalize_class_weights(sig_data, bkg_data):
    sig = {k: np.asarray(v).copy() for k, v in sig_data.items()}
    bkg = {k: np.asarray(v).copy() for k, v in bkg_data.items()}

    sig_weight_sum = np.sum(sig["weight"])
    bkg_weight_sum = np.sum(bkg["weight"])

    sig["weight"] = sig["weight"] / sig_weight_sum
    bkg["weight"] = bkg["weight"] / bkg_weight_sum
    return sig, bkg


def make_dataloaders(data, training_features, constraint_var, batch_size):
    labels_str = np.asarray(data["label"]).astype(np.int32).astype(str)
    dataset_str = np.asarray(data["dataset_idx"]).astype(np.int64).astype(str)
    stratify_key = np.char.add(np.char.add(labels_str, "_"), dataset_str)

    unique_keys, unique_counts = np.unique(stratify_key, return_counts=True)
    rare_keys = unique_keys[unique_counts < 2]
    if len(rare_keys) > 0:
        rare_mask = np.isin(stratify_key, rare_keys)
        stratify_key[rare_mask] = np.char.add(labels_str[rare_mask], "_rare")

    all_indices = np.arange(_data_length(data))

    train_idx, val_idx = train_test_split(
        all_indices,
        test_size=0.2,
        random_state=42,
        stratify=stratify_key,
    )

    feature_matrix = np.column_stack([data[f] for f in training_features]).astype(np.float32, copy=False)
    constraint_values = np.asarray(data[constraint_var], dtype=np.float32).reshape(-1, 1)
    labels = np.asarray(data["label"], dtype=np.float32)
    weights = np.asarray(data["weight"], dtype=np.float32)

    train_loader = get_dataloader(
        dnn_input_data=torch.from_numpy(feature_matrix[train_idx]),
        constraint_data=torch.from_numpy(constraint_values[train_idx]),
        labels=torch.from_numpy(labels[train_idx]),
        weights=torch.from_numpy(weights[train_idx]),
        batch_size=batch_size,
        use_sampler=False,
    )

    val_loader = get_dataloader(
        dnn_input_data=torch.from_numpy(feature_matrix[val_idx]),
        constraint_data=torch.from_numpy(constraint_values[val_idx]),
        labels=torch.from_numpy(labels[val_idx]),
        weights=torch.from_numpy(weights[val_idx]),
        batch_size=batch_size,
        use_sampler=False,
        is_validation=True,
    )

    return train_loader, val_loader

def run_training(model, train_loader, val_loader, output_dir, max_epochs, devices=[0], check_val_every_n_epoch=5):
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    logger = TensorBoardLogger(save_dir=str(run_dir), name="lightning_logs")

    checkpoint = ModelCheckpoint(
        dirpath=str(Path(logger.log_dir) / "checkpoints"),
        filename=f"{model.flavor}-abcdisco-{{epoch:03d}}-{{val_loss:.4f}}",
        monitor="val_loss",
        mode="min",
        save_top_k=5,
        save_weights_only=True,
    )

    use_gpu = torch.cuda.is_available()
    trainer = Trainer(
        max_epochs=max_epochs,
        accelerator="gpu" if use_gpu else "cpu",
        devices=devices if use_gpu else None,
        logger=logger,
        check_val_every_n_epoch=check_val_every_n_epoch,
        callbacks=[checkpoint],
    )

    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    return trainer


def main():
    parser = ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--flavor", choices=["single", "double"], default=None, help="Training flavor: single (one output) or double (two outputs)",)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    flavor = args.flavor if args.flavor is not None else cfg.get("flavor", "single")
    logging.info("Using flavor=%s", flavor)

    training_features, feature_transforms = parse_training_features(cfg["training_features"])
    constraint_var = cfg["constraint_var"]
    derived_vars_cfg = _normalize_derived_vars_cfg(cfg.get("derived_vars", {}))
    if flavor == "double" and constraint_var not in training_features:
        training_features.append(constraint_var)
        feature_transforms[constraint_var] = cfg.get("constraint_as_feature_transform", "none")
        logging.info(
            "Double flavor: added constraint_var '%s' to training features as regular input",
            constraint_var,
        )

    if cfg.get("auto_include_derived_vars", False):
        auto_tf = cfg.get("auto_include_derived_vars_transform", "none")
        added_count = 0
        for derived_name in derived_vars_cfg.keys():
            if derived_name in training_features:
                continue
            training_features.append(derived_name)
            feature_transforms[derived_name] = auto_tf
            added_count += 1
        logging.info(
            "Auto-include derived vars enabled: added %d derived features with transform='%s'",
            added_count,
            auto_tf,
        )

    derived_var_names = set(derived_vars_cfg.keys())
    derived_input_vars = _collect_derived_input_vars(derived_vars_cfg)

    load_training_features = [f for f in training_features if f not in derived_var_names]
    load_constraint = [] if constraint_var in derived_var_names else [constraint_var]
    load_features = list(dict.fromkeys(load_training_features + load_constraint + derived_input_vars))
    extra_vars = cfg.get("extra_vars", [])
    if "weight" not in extra_vars:
        extra_vars.append("weight")

    sig_base = cfg.get("sig_base_path", cfg.get("input_base_path", ""))
    bkg_base = cfg.get("bkg_base_path", cfg.get("input_base_path", ""))

    sig_paths = resolve_paths(sig_base, cfg["sig_path"])
    bkg_paths = resolve_paths(bkg_base, cfg["bkg_path"])
    io_workers = int(cfg.get("io_workers", min(8, os.cpu_count() or 1)))
    logging.info("Using io_workers=%d for ROOT loading", io_workers)

    logging.info("Loading signal data...")
    sig_data = load_data(sig_paths, load_features, extra_vars, num_workers=io_workers)
    logging.info("Loading background data...")
    bkg_data = load_data(bkg_paths, load_features, extra_vars, num_workers=io_workers)


    logging.info("Signal samples: %d, Background samples: %d", _data_length(sig_data), _data_length(bkg_data))
    if cfg.get("preselection"):
        sig_mask = _evaluate_preselection_mask(sig_data, cfg["preselection"])
        bkg_mask = _evaluate_preselection_mask(bkg_data, cfg["preselection"])
        sig_data = _apply_mask(sig_data, sig_mask)
        bkg_data = _apply_mask(bkg_data, bkg_mask)
    logging.info(
        "After preselection - Signal samples: %d, Background samples: %d",
        _data_length(sig_data),
        _data_length(bkg_data),
    )

    sig_data["label"] = np.ones(_data_length(sig_data), dtype=np.float32)
    bkg_data["label"] = np.zeros(_data_length(bkg_data), dtype=np.float32)
    sig_data, bkg_data = normalize_class_weights(sig_data, bkg_data)

    logging.info("Preprocessing data...")
    combined_keys = set(sig_data.keys()) | set(bkg_data.keys())
    data = {
        key: np.concatenate([sig_data.get(key, np.array([])), bkg_data.get(key, np.array([]))])
        for key in combined_keys
    }
    data = apply_derived_vars(data, derived_vars_cfg)
    data = preprocess_data(data, training_features, feature_transforms, constraint_var)

    logging.info("Creating data loaders...")
    train_loader, val_loader = make_dataloaders(
        data=data,
        training_features=training_features,
        constraint_var=constraint_var,
        batch_size=cfg.get("batch_size", 4096),
    )

    lightning_model = ABCDLightningModule(
        input_size=len(training_features),
        hidden_layers=cfg.get("architecture", [64, 32, 16]),
        learning_rate=cfg.get("learning_rate", 1e-3),
        bce_weight=cfg.get("bce_weight", 1.0),
        disco_lambda=cfg.get("disco_lambda", 0.0),
        closure_lambda=cfg.get("closure_lambda", 0.0),
        closure_n_events_min=cfg.get("closure_n_events_min", 10),
        closure_symmetrize=cfg.get("closure_symmetrize", True),
        flavor=flavor,
        use_batchnorm=cfg.get("use_batchnorm", True),
        dropout=cfg.get("dropout", 0.0),
        weight_decay=cfg.get("weight_decay", 1e-2),
        label_smoothing=cfg.get("label_smoothing", 0.0),
    )

    output_dir = cfg.get("output", "simple_abcdisco_output")

    run_training(
        model=lightning_model,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=output_dir,
        max_epochs=cfg.get("n_epochs", 100),
        devices=cfg.get("devices", [0]),
        check_val_every_n_epoch=cfg.get("check_val_every_n_epoch", 5),
    )

    logging.info("Training finished.")

if __name__ == "__main__":
    main()
