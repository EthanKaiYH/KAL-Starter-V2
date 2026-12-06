"""S4: Stratified paired bootstrap significance test + 5-gate submission finalization."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils_io import (
    Tee,
    fast_auc,
    load_competition_data,
    load_config,
    make_cv_splitter,
    resolve_path,
    score_binary,
    verify_fold_alignment,
)


def paired_bootstrap_all(
    y: np.ndarray,
    p_base: np.ndarray,
    p_cand: np.ndarray,
    n_iter: int = 2000,
    seed: int = 42,
) -> dict:
    """Stratified paired bootstrap for delta AUC, delta Brier, and delta LogLoss."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    pb = np.clip(p_base, 1e-15, 1.0 - 1e-15)
    pc = np.clip(p_cand, 1e-15, 1.0 - 1e-15)

    d_auc = np.empty(n_iter, dtype=np.float64)
    d_brier = np.empty(n_iter, dtype=np.float64)
    d_loss = np.empty(n_iter, dtype=np.float64)

    for i in range(n_iter):
        idx = np.concatenate([
            pos_idx[rng.integers(0, n_pos, size=n_pos)],
            neg_idx[rng.integers(0, n_neg, size=n_neg)],
        ])
        yi = y[idx]
        pbi, pci = pb[idx], pc[idx]
        d_auc[i] = fast_auc(yi, pci) - fast_auc(yi, pbi)
        d_brier[i] = float(np.mean((pci - yi) ** 2) - np.mean((pbi - yi) ** 2))
        d_loss[i] = float(
            -np.mean(yi * np.log(pci) + (1.0 - yi) * np.log(1.0 - pci))
            + np.mean(yi * np.log(pbi) + (1.0 - yi) * np.log(1.0 - pbi))
        )

    def _stat(arr: np.ndarray, higher_better: bool) -> dict:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_one = float(np.mean(arr <= 0.0)) if higher_better else float(np.mean(arr >= 0.0))
        return {
            "mean": float(np.mean(arr)),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "p_one_sided": p_one,
        }

    return {
        "delta_auc": _stat(d_auc, True),
        "delta_brier": _stat(d_brier, False),
        "delta_logloss": _stat(d_loss, False),
    }


def run_5_gates(sub_df: pd.DataFrame, sample_sub: pd.DataFrame, out_path: Path, id_col: str, target_col: str) -> dict:
    """Execute 5-gate submission verification."""
    gates = {}
    gates["gate1_non_empty"] = out_path.exists() and out_path.stat().st_size > 0
    gates["gate2_shape_and_cols"] = (
        sub_df.shape == sample_sub.shape and list(sub_df.columns) == list(sample_sub.columns)
    )
    gates["gate3_id_alignment"] = bool(np.array_equal(sub_df[id_col].to_numpy(), sample_sub[id_col].to_numpy()))
    vals = sub_df[target_col].to_numpy()
    gates["gate4_no_nan_inf"] = bool(np.all(np.isfinite(vals)))
    gates["gate5_prob_range"] = bool(np.all((vals >= 0.0) & (vals <= 1.0)))
    gates["all_passed"] = all(gates.values())
    return gates


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="KAL V2.0 S4 Significance & Finalize")
    parser.add_argument("--config", required=True, help="Path to competition YAML config")
    parser.add_argument("--bootstrap-iter", type=int, default=None, help="Override bootstrap iterations")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    cache_dir = resolve_path(cfg, cfg["paths"]["cache_dir"])
    oof_dir = resolve_path(cfg, cfg["paths"]["oof_dir"])
    test_dir = resolve_path(cfg, cfg["paths"]["test_preds_dir"])
    sub_out_path = resolve_path(cfg, cfg["paths"]["submission_path"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    log = Tee(cache_dir / "s4_finalize.log")
    train_df, _, sample_sub, y, _, _, _ = load_competition_data(cfg)
    id_col = cfg["data"]["id_column"]
    target_col = cfg["data"]["target_column"]

    splitter = make_cv_splitter(cfg)
    folds = list(splitter.split(train_df, y))
    fold_id = np.empty(len(train_df), dtype=np.int64)
    for f, (_, va_idx) in enumerate(folds):
        fold_id[va_idx] = f

    s0_df = pd.read_parquet(oof_dir / "oof_s0_baseline.parquet")
    ens_df = pd.read_parquet(oof_dir / "oof_ensemble_weighted.parquet")
    verify_fold_alignment(s0_df, train_df[id_col].to_numpy(), fold_id, id_col=id_col)
    verify_fold_alignment(ens_df, train_df[id_col].to_numpy(), fold_id, id_col=id_col)

    p_s0 = s0_df["pred"].to_numpy()
    p_ens = ens_df["pred"].to_numpy()

    n_iter = args.bootstrap_iter if args.bootstrap_iter is not None else int(cfg["bootstrap"].get("n_iterations", 2000))
    seed = int(cfg["bootstrap"].get("random_state", 42))
    boot = paired_bootstrap_all(y, p_s0, p_ens, n_iter=n_iter, seed=seed)

    fold_wins = sum(
        1 for _, va in folds
        if score_binary(y[va], p_ens[va])["roc_auc"] > score_binary(y[va], p_s0[va])["roc_auc"]
    )
    log.log(f"[S4] Paired Bootstrap ({n_iter} iters) delta AUC: {boot['delta_auc']['mean']:+.8f} "
            f"95% CI [{boot['delta_auc']['ci95_low']:+.8f}, {boot['delta_auc']['ci95_high']:+.8f}], "
            f"p={boot['delta_auc']['p_one_sided']:.6f}, fold_wins={fold_wins}/{len(folds)}")

    test_ens = pd.read_parquet(test_dir / "test_ensemble_weighted.parquet")
    sub_df = sample_sub.copy()
    sub_df[target_col] = test_ens["pred"].to_numpy()
    sub_out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(sub_out_path, index=False)

    gates = run_5_gates(sub_df, sample_sub, sub_out_path, id_col=id_col, target_col=target_col)
    md5 = hashlib.md5(sub_out_path.read_bytes()).hexdigest()
    log.log(f"[S4] 5-Gate Check: {gates} | MD5: {md5}")
    if not gates["all_passed"]:
        raise RuntimeError(f"Submission failed 5-gate verification: {gates}")

    summary = {
        "stage": "S4",
        "bootstrap": boot,
        "fold_wins": fold_wins,
        "n_folds": len(folds),
        "gates": gates,
        "submission_md5": md5,
        "total_sec": time.perf_counter() - t0,
    }
    (cache_dir / "s4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.log(f"[S4] Done in {summary['total_sec']:.2f}s. Final submission: {sub_out_path}")
    log.close()


if __name__ == "__main__":
    main()
