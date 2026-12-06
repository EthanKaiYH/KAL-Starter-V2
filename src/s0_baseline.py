"""S0: Protocol freeze + fold-internal preprocessing + LightGBM anchor + Bootstrap CI."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from src.utils_io import (
    Tee,
    load_competition_data,
    load_config,
    make_cv_splitter,
    resolve_path,
    score_binary,
    stratified_bootstrap,
)


def build_fold_matrices(
    df: pd.DataFrame,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    feature_cols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    test_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Fold-internal OrdinalEncoder for categoricals and train-fold median imputation."""
    x_tr = df.iloc[tr_idx][feature_cols].copy()
    x_va = df.iloc[va_idx][feature_cols].copy()
    x_te = test_df[feature_cols].copy() if test_df is not None else None

    if num_cols:
        medians = x_tr[num_cols].median()
        x_tr[num_cols] = x_tr[num_cols].fillna(medians)
        x_va[num_cols] = x_va[num_cols].fillna(medians)
        if x_te is not None:
            x_te[num_cols] = x_te[num_cols].fillna(medians)

    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)
        x_tr[cat_cols] = enc.fit_transform(x_tr[cat_cols].astype(str))
        x_va[cat_cols] = enc.transform(x_va[cat_cols].astype(str))
        if x_te is not None:
            x_te[cat_cols] = enc.transform(x_te[cat_cols].astype(str))

    return x_tr, x_va, x_te


def plot_reliability(y: np.ndarray, p: np.ndarray, out_path: Path, n_bins: int = 10) -> None:
    """Save 10-bin reliability diagram."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(p, bins[1:-1])
    mean_pred, frac_pos = [], []
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            mean_pred.append(float(np.mean(p[mask])))
            frac_pos.append(float(np.mean(y[mask])))

    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly calibrated")
    ax.plot(mean_pred, frac_pos, "o-", lw=1.8, label="S0 LightGBM")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("S0 Reliability Diagram")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="KAL V2.0 S0 Baseline")
    parser.add_argument("--config", required=True, help="Path to competition YAML config")
    parser.add_argument("--bootstrap-iter", type=int, default=None, help="Override bootstrap iterations")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    cache_dir = resolve_path(cfg, cfg["paths"]["cache_dir"])
    oof_dir = resolve_path(cfg, cfg["paths"]["oof_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    log = Tee(cache_dir / "s0_baseline.log")
    log.log(f"[S0] Competition: {cfg['competition']['name']} ({cfg['competition']['slug']})")

    train_df, test_df, _, y, feature_cols, num_cols, cat_cols = load_competition_data(cfg)
    id_col = cfg["data"]["id_column"]
    log.log(f"[S0] Train shape: {train_df.shape}, Test shape: {test_df.shape}, Features: {len(feature_cols)} ({len(num_cols)} num, {len(cat_cols)} cat)")

    splitter = make_cv_splitter(cfg)
    folds = list(splitter.split(train_df, y))
    fold_id = np.empty(len(train_df), dtype=np.int64)
    oof_pred = np.empty(len(train_df), dtype=np.float64)
    fold_aucs = []

    lgb_params = dict(cfg["models"].get("lgb_params", {}))
    t_train_start = time.perf_counter()
    for f, (tr_idx, va_idx) in enumerate(folds):
        fold_id[va_idx] = f
        x_tr, x_va, _ = build_fold_matrices(train_df, tr_idx, va_idx, feature_cols, num_cols, cat_cols)
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(x_tr, y[tr_idx])
        p_va = model.predict_proba(x_va)[:, 1]
        oof_pred[va_idx] = p_va
        f_auc = score_binary(y[va_idx], p_va)["roc_auc"]
        fold_aucs.append(f_auc)
        log.log(f"[S0] Fold {f} ROC-AUC: {f_auc:.8f}")

    train_sec = time.perf_counter() - t_train_start
    metrics = score_binary(y, oof_pred)
    log.log(f"[S0] OOF ROC-AUC: {metrics['roc_auc']:.8f} | Brier: {metrics['brier_score']:.8f} | LogLoss: {metrics['log_loss']:.8f}")

    n_iter = args.bootstrap_iter if args.bootstrap_iter is not None else int(cfg["bootstrap"].get("n_iterations", 2000))
    seed = int(cfg["bootstrap"].get("random_state", 42))
    conf = float(cfg["bootstrap"].get("confidence_level", 0.95))
    t_boot = time.perf_counter()
    boot = stratified_bootstrap(y, oof_pred, n_iter=n_iter, seed=seed, confidence_level=conf)
    boot_sec = time.perf_counter() - t_boot
    log.log(f"[S0] Bootstrap ({n_iter} iters, {boot_sec:.2f}s) AUC 95% CI: [{boot['roc_auc']['ci_low']:.8f}, {boot['roc_auc']['ci_high']:.8f}]")

    oof_df = pd.DataFrame({
        id_col: train_df[id_col].to_numpy(),
        "target": y,
        "fold_id": fold_id,
        "pred": oof_pred,
    })
    oof_path = oof_dir / "oof_s0_baseline.parquet"
    oof_df.to_parquet(oof_path, index=False)

    plot_reliability(y, oof_pred, reports_dir / "reliability_s0.png")

    summary = {
        "stage": "S0",
        "metrics": metrics,
        "fold_aucs": fold_aucs,
        "bootstrap": boot,
        "timing_sec": {"train": train_sec, "bootstrap": boot_sec, "total": time.perf_counter() - t0},
        "oof_path": str(oof_path),
    }
    (cache_dir / "s0_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.log(f"[S0] Done in {summary['timing_sec']['total']:.2f}s. Saved {oof_path}")
    log.close()


if __name__ == "__main__":
    main()
