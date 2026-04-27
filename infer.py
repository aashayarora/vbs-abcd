import logging
import csv
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import auc, roc_curve
from tqdm import tqdm

from main import (
    load_config,
    resolve_paths,
    parse_training_features,
    load_data,
    preprocess_data,
    _normalize_derived_vars_cfg,
    _collect_derived_input_vars,
    apply_derived_vars,
)
from model import ABCDLightningModule


def _data_length(data):
    if not data:
        return 0
    first_key = next(iter(data))
    return len(np.asarray(data[first_key]))


def _concat_sig_bkg(sig_data, bkg_data):
    column_order = list(sig_data.keys())
    for key in bkg_data.keys():
        if key not in sig_data:
            column_order.append(key)

    combined = {}
    for key in column_order:
        sig_col = np.asarray(sig_data.get(key, np.array([])))
        bkg_col = np.asarray(bkg_data.get(key, np.array([])))
        combined[key] = np.concatenate([sig_col, bkg_col])

    n_sig = _data_length(sig_data)
    n_bkg = _data_length(bkg_data)
    combined["label"] = np.concatenate(
        [
            np.ones(n_sig, dtype=np.int32),
            np.zeros(n_bkg, dtype=np.int32),
        ]
    )
    return combined


def _write_csv_numpy(data, output_csv):
    columns = list(data.keys())
    arrays = [np.asarray(data[col]) for col in columns]

    if not arrays:
        Path(output_csv).write_text("\n", encoding="utf-8")
        return

    lengths = {arr.shape[0] for arr in arrays}
    if len(lengths) != 1:
        raise ValueError(f"All output columns must have the same length, got lengths={sorted(lengths)}")

    all_numeric = all(np.issubdtype(arr.dtype, np.number) for arr in arrays)
    if all_numeric:
        matrix = np.column_stack(arrays)
        np.savetxt(
            output_csv,
            matrix,
            delimiter=",",
            header=",".join(columns),
            comments="",
            fmt="%.10g",
        )
        return

    def _format_cell(val):
        if isinstance(val, (np.floating, float)):
            return f"{float(val):.10g}"
        if isinstance(val, (np.integer, int)):
            return str(int(val))
        if isinstance(val, (np.bool_, bool)):
            return str(int(val))
        if isinstance(val, bytes):
            return val.decode("utf-8")
        return str(val)

    output_path = Path(output_csv)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in zip(*arrays):
            writer.writerow([_format_cell(v) for v in row])


def _resolve_flavor(cli_flavor, cfg):
    flavor = cli_flavor if cli_flavor is not None else cfg.get("flavor", "single")
    if flavor not in {"single", "double"}:
        raise ValueError("flavor must be one of: single, double")
    return flavor


def _latest_version_dir(output_dir: Path, flavor) -> Path:
    logs_dir = output_dir / flavor
    version_dirs = [p for p in logs_dir.glob("version_*") if p.is_dir()]
    if not version_dirs:
        raise FileNotFoundError(f"No version_* directories found under {logs_dir}")

    def _version_key(path: Path):
        suffix = path.name.replace("version_", "")
        try:
            return (0, int(suffix))
        except ValueError:
            return (1, path.stat().st_mtime)

    return sorted(version_dirs, key=_version_key)[-1]


def _latest_checkpoint_from_config(cfg, flavor) -> Path:
    output_dir = Path(cfg.get("output", "simple_abcdisco_output"))
    version_dir = _latest_version_dir(output_dir, flavor=flavor)
    ckpt_dir = version_dir / "checkpoints"
    ckpts = [p for p in ckpt_dir.glob("*.ckpt") if p.is_file()]
    if not ckpts:
        raise FileNotFoundError(f"No .ckpt files found under {ckpt_dir}")
    return sorted(ckpts, key=lambda p: p.stat().st_mtime)[-1]


def _inference_output_dir_from_checkpoint(checkpoint_path: Path) -> Path:
    # Typical layout: .../lightning_logs/version_x/checkpoints/<file>.ckpt
    if checkpoint_path.parent.name == "checkpoints":
        return checkpoint_path.parent.parent
    return checkpoint_path.parent


def _build_model_from_config(cfg, flavor, input_size, checkpoint_path, device):
    model = ABCDLightningModule(
        input_size=input_size,
        hidden_layers=cfg.get("architecture", [64, 32, 16]),
        learning_rate=cfg.get("learning_rate", 1e-3),
        bce_weight=cfg.get("bce_weight", 1.0),
        disco_lambda=cfg.get("disco_lambda", 0.0),
        flavor=flavor,
        use_batchnorm=cfg.get("use_batchnorm", True),
        dropout=cfg.get("dropout", 0.0),
    )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    else:
        model.load_state_dict(checkpoint, strict=True)

    model.to(device)
    model.eval()
    return model


def _batched_scores(model, features_tensor, batch_size, flavor, device):
    scores_0 = []
    scores_1 = []

    with torch.no_grad():
        for start in tqdm(range(0, len(features_tensor), batch_size), desc="Inferring events"):
            batch = features_tensor[start:start + batch_size].to(device)
            logits = model(batch)
            if logits.ndim == 1:
                logits = logits.unsqueeze(-1)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            scores_0.append(probs[:, 0])
            if flavor == "double":
                scores_1.append(probs[:, 1])

    out_0 = np.concatenate(scores_0) if scores_0 else np.array([], dtype=np.float32)
    out_1 = np.concatenate(scores_1) if scores_1 else np.array([], dtype=np.float32)
    return out_0, out_1


def _plot_roc_curves(data, flavor, output_path):
    labels = np.asarray(data["label"])
    weights = np.asarray(data["weight"]) if "weight" in data else None

    plt.figure(figsize=(8, 7))

    roc_series = [
        ("DNN", "dnn_score")
    ] if flavor == "single" else [
        ("DNN 0", "dnn_0_score"),
        ("DNN 1", "dnn_1_score"),
    ]

    for label_name, score_col in roc_series:
        fpr, tpr, _ = roc_curve(labels, np.asarray(data[score_col]), sample_weight=weights)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, linewidth=2, label=f"{label_name} (AUC={roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve ({flavor} flavor)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def _plot_score_densities(data, flavor, output_path):
    score_cols = ["dnn_score"] if flavor == "single" else ["dnn_0_score", "dnn_1_score"]
    fig, axes = plt.subplots(1, len(score_cols), figsize=(8 * len(score_cols), 6), squeeze=False)

    labels = np.asarray(data["label"])
    sig_mask = labels == 1
    bkg_mask = labels == 0

    if "weight" in data:
        weights = np.asarray(data["weight"])
        sig_w = weights[sig_mask]
        bkg_w = weights[bkg_mask]
    else:
        sig_w = None
        bkg_w = None

    for idx, col in enumerate(score_cols):
        ax = axes[0, idx]
        values = np.asarray(data[col])
        ax.hist(
            values[sig_mask],
            bins=50,
            range=(0, 1),
            weights=sig_w,
            density=True,
            histtype="step",
            linewidth=2,
            label="Signal",
            color="tab:red",
        )
        ax.hist(
            values[bkg_mask],
            bins=50,
            range=(0, 1),
            weights=bkg_w,
            density=True,
            histtype="step",
            linewidth=2,
            label="Background",
            color="tab:blue",
        )
        ax.set_xlabel(col)
        ax.set_ylabel("Density")
        ax.set_title(f"Score density: {col}")
        ax.legend(loc="best")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    parser = ArgumentParser(description="Run inference and export original rows + DNN scores to CSV")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to model checkpoint (.ckpt). If omitted, auto-picks newest checkpoint from latest lightning_logs/version_*.",
    )
    parser.add_argument("--flavor", choices=["single", "double"], default=None, help="Override flavor")
    parser.add_argument("--batch-size", type=int, default=None, help="Inference batch size")
    parser.add_argument("--output-csv", default=None, help="Output CSV path")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    flavor = _resolve_flavor(args.flavor, cfg)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else _latest_checkpoint_from_config(cfg, flavor=flavor)
    logging.info("Using checkpoint: %s", checkpoint_path)

    training_features, feature_transforms = parse_training_features(cfg["training_features"])
    constraint_var = cfg["constraint_var"]
    derived_vars_cfg = _normalize_derived_vars_cfg(cfg.get("derived_vars", {}))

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

    if flavor == "double" and constraint_var not in training_features:
        training_features.append(constraint_var)
        feature_transforms[constraint_var] = cfg.get("constraint_as_feature_transform", "none")

    derived_names = set(derived_vars_cfg.keys())
    raw_training_features = [feat for feat in training_features if feat not in derived_names]
    derived_input_vars = _collect_derived_input_vars(derived_vars_cfg)
    load_constraint = [] if constraint_var in derived_names else [constraint_var]
    load_features = list(dict.fromkeys(raw_training_features + load_constraint + derived_input_vars))

    extra_vars = list(cfg.get("extra_vars", []))
    if "weight" not in extra_vars:
        extra_vars.append("weight")

    sig_base = cfg.get("sig_base_path", cfg.get("input_base_path", ""))
    bkg_base = cfg.get("bkg_base_path", cfg.get("input_base_path", ""))
    sig_paths = resolve_paths(sig_base, cfg["sig_path"])
    bkg_paths = resolve_paths(bkg_base, cfg["bkg_path"])

    logging.info("Loading signal data for inference...")
    sig_df = load_data(sig_paths, load_features, extra_vars)
    logging.info("Loading background data for inference...")
    bkg_df = load_data(bkg_paths, load_features, extra_vars)

    full_inference_data = _concat_sig_bkg(sig_df, bkg_df)
    full_inference_data = apply_derived_vars(full_inference_data, derived_vars_cfg)

    logging.info("Preprocessing inference features...")
    processed = preprocess_data(
        full_inference_data,
        training_features=training_features,
        feature_transforms=feature_transforms,
        constraint_var=constraint_var,
    )

    feature_matrix = np.column_stack([processed[f] for f in training_features]).astype(np.float32, copy=False)
    features_tensor = torch.from_numpy(feature_matrix)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model_from_config(
        cfg=cfg,
        flavor=flavor,
        input_size=len(training_features),
        checkpoint_path=checkpoint_path,
        device=device,
    )

    batch_size = args.batch_size or cfg.get("batch_size", 8192)
    score_0, score_1 = _batched_scores(model, features_tensor, batch_size, flavor, device)

    if flavor == "single":
        full_inference_data["dnn_score"] = score_0
    else:
        full_inference_data["dnn_0_score"] = score_0
        full_inference_data["dnn_1_score"] = score_1

    default_out = _inference_output_dir_from_checkpoint(checkpoint_path) / f"predictions_{flavor}.csv"
    output_csv = Path(args.output_csv) if args.output_csv else default_out
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    logging.info("Writing inference CSV to %s", output_csv)
    _write_csv_numpy(full_inference_data, output_csv)
    logging.info("Done. Wrote %d rows.", _data_length(full_inference_data))

    roc_path = output_csv.with_name(f"{output_csv.stem}_roc.png")
    density_path = output_csv.with_name(f"{output_csv.stem}_score_density.png")
    _plot_roc_curves(full_inference_data, flavor=flavor, output_path=roc_path)
    _plot_score_densities(full_inference_data, flavor=flavor, output_path=density_path)
    logging.info("Saved ROC plot to %s", roc_path)
    logging.info("Saved score density plot to %s", density_path)


if __name__ == "__main__":
    main()
