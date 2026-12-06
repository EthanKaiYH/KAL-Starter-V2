"""S2: Feature ablation + negative control (row-shuffled noise baseline) + retention criteria."""

from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.s0_baseline import build_fold_matrices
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


def paired_auc_bootstrap_ci(
    y: np.ndarray,
    p_base: np.ndarray,
    p_cand: np.ndarray,
    n_iter: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Stratified paired bootstrap 95% CI for delta ROC-AUC (cand - base)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    deltas = np.empty(n_iter, dtype=np.float64)
    for i in range(n_iter):
        idx = np.concatenate([
            pos_idx[rng.integers(0, n_pos, size=n_pos)],
            neg_idx[rng.integers(0, n_neg, size=n_neg)],
        ])
        deltas[i] = fast_auc(y[idx], p_cand[idx]) - fast_auc(y[idx], p_base[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi)


def run_lgb_oof(
    train_df: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    feature_cols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    lgb_params: dict[str, Any],
    extra_fn: Any = None,
    extra_cols: list[str] | None = None,
    noise_seed: int | None = None,
) -> tuple[np.ndarray, list[float]]:
    """Run 5-fold LightGBM OOF with optional fold-internal extra features or noise column."""
    oof = np.empty(len(train_df), dtype=np.float64)
    fold_aucs: list[float] = []
    rng = np.random.default_rng(noise_seed) if noise_seed is not None else None

    for tr_idx, va_idx in folds:
        x_tr, x_va, _ = build_fold_matrices(train_df, tr_idx, va_idx, feature_cols, num_cols, cat_cols)
        if extra_fn is not None and extra_cols:
            tr_ext, (va_ext,) = extra_fn(train_df.iloc[tr_idx], [train_df.iloc[va_idx]], extra_cols)
            for c in extra_cols:
                x_tr[c] = tr_ext[c].to_numpy()
                x_va[c] = va_ext[c].to_numpy()
        if rng is not None:
            x_tr["_neg_ctrl_noise"] = rng.normal(0.0, 1.0, size=len(x_tr))
            x_va["_neg_ctrl_noise"] = rng.normal(0.0, 1.0, size=len(x_va))

        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(x_tr, y[tr_idx])
        p_va = model.predict_proba(x_va)[:, 1]
        oof[va_idx] = p_va
        fold_aucs.append(score_binary(y[va_idx], p_va)["roc_auc"])

    return oof, fold_aucs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="KAL V2.0 S2 Feature Ablation & Negative Control")
    parser.add_argument("--config", required=True, help="Path to competition YAML config")
    parser.add_argument("--features-module", default=None, help="Optional Python module with build_fold_features & CANDIDATES")
    parser.add_argument("--boot-iter", type=int, default=500, help="Paired bootstrap iterations for ablation")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    cache_dir = resolve_path(cfg, cfg["paths"]["cache_dir"])
    oof_dir = resolve_path(cfg, cfg["paths"]["oof_dir"])
    reports_dir = resolve_path(cfg, cfg["paths"]["reports_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    log = Tee(cache_dir / "s2_ablation.log")
    train_df, _, _, y, feature_cols, num_cols, cat_cols = load_competition_data(cfg)
    id_col = cfg["data"]["id_column"]
    splitter = make_cv_splitter(cfg)
    folds = list(splitter.split(train_df, y))
    fold_id = np.empty(len(train_df), dtype=np.int64)
    for f, (_, va_idx) in enumerate(folds):
        fold_id[va_idx] = f

    s0_oof_df = pd.read_parquet(oof_dir / "oof_s0_baseline.parquet")
    verify_fold_alignment(s0_oof_df, train_df[id_col].to_numpy(), fold_id, id_col=id_col)
    s0_pred = s0_oof_df["pred"].to_numpy()
    s0_auc = score_binary(y, s0_pred)["roc_auc"]
    s0_fold_aucs = [score_binary(y[va], s0_pred[va])["roc_auc"] for _, va in folds]
    log.log(f"[S2] S0 Anchor OOF ROC-AUC: {s0_auc:.8f}")

    lgb_params = dict(cfg["models"].get("lgb_params", {}))
    stable_cfg = cfg["s2_ablation"]["stable_if"]
    noise_seeds = cfg["s2_ablation"].get("noise_control_seeds", [101, 202, 303])

    # 1. Negative control: pure noise column
    noise_deltas = []
    for seed in noise_seeds:
        p_noise, _ = run_lgb_oof(train_df, y, folds, feature_cols, num_cols, cat_cols, lgb_params, noise_seed=seed)
        d = score_binary(y, p_noise)["roc_auc"] - s0_auc
        noise_deltas.append(d)
        log.log(f"[S2] Negative Control (seed={seed}) delta AUC: {d:+.8f}")

    # 2. Candidate features ablation (if module provided)
    ablation_runs = []
    retained_features: list[str] = []
    if args.features_module:
        mod = importlib.import_module(args.features_module)
        candidates = list(getattr(mod, "CANDIDATES", []))
        build_fn = getattr(mod, "build_fold_features")
        log.log(f"[S2] Running ablation on {len(candidates)} candidates from {args.features_module}")

        single_results = []
        for feat in candidates:
            p_cand, f_aucs = run_lgb_oof(
                train_df, y, folds, feature_cols, num_cols, cat_cols, lgb_params,
                extra_fn=build_fn, extra_cols=[feat],
            )
            auc_c = score_binary(y, p_cand)["roc_auc"]
            delta = auc_c - s0_auc
            improved = sum(1 for a, b in zip(f_aucs, s0_fold_aucs) if a > b)
            ci_lo, ci_hi = paired_auc_bootstrap_ci(y, s0_pred, p_cand, n_iter=args.boot_iter)
            stable = (
                delta > stable_cfg["oof_delta_gt"]
                and improved >= stable_cfg["min_folds_improved"]
                and ci_lo > stable_cfg["paired_ci95_lower_gt"]
            )
            rec = {
                "run": f"S0+{feat}",
                "features": [feat],
                "oof_auc": auc_c,
                "delta_auc": delta,
                "folds_improved": improved,
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "stable": stable,
            }
            single_results.append(rec)
            ablation_runs.append(rec)
            log.log(f"[S2] {rec['run']}: AUC={auc_c:.8f} (delta={delta:+.8f}, folds={improved}/{len(folds)}, CI95=[{ci_lo:+.8f}, {ci_hi:+.8f}], stable={stable})")

        # Cumulative prefix sorted by single-feature delta_auc descending
        ordered = [r["features"][0] for r in sorted(single_results, key=lambda x: x["delta_auc"], reverse=True)]
        for k in range(2, len(ordered) + 1):
            prefix = ordered[:k]
            p_cand, f_aucs = run_lgb_oof(
                train_df, y, folds, feature_cols, num_cols, cat_cols, lgb_params,
                extra_fn=build_fn, extra_cols=prefix,
            )
            auc_c = score_binary(y, p_cand)["roc_auc"]
            delta = auc_c - s0_auc
            improved = sum(1 for a, b in zip(f_aucs, s0_fold_aucs) if a > b)
            ci_lo, ci_hi = paired_auc_bootstrap_ci(y, s0_pred, p_cand, n_iter=args.boot_iter)
            stable = (
                delta > stable_cfg["oof_delta_gt"]
                and improved >= stable_cfg["min_folds_improved"]
                and ci_lo > stable_cfg["paired_ci95_lower_gt"]
            )
            rec = {
                "run": f"S0+cum{k}",
                "features": prefix,
                "oof_auc": auc_c,
                "delta_auc": delta,
                "folds_improved": improved,
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "stable": stable,
            }
            ablation_runs.append(rec)
            log.log(f"[S2] {rec['run']}: AUC={auc_c:.8f} (delta={delta:+.8f}, folds={improved}/{len(folds)}, CI95=[{ci_lo:+.8f}, {ci_hi:+.8f}], stable={stable})")

        stable_runs = [r for r in ablation_runs if r["stable"]]
        if stable_runs:
            best = max(stable_runs, key=lambda x: x["oof_auc"])
            retained_features = best["features"]
    else:
        log.log("[S2] No --features-module provided; ran negative control baseline only.")

    summary = {
        "stage": "S2",
        "s0_auc": s0_auc,
        "noise_control_deltas": noise_deltas,
        "ablation_runs": ablation_runs,
        "retained_features": retained_features,
        "total_sec": time.perf_counter() - t0,
    }
    (cache_dir / "s2_ablation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.log(f"[S2] Retained features: {retained_features}. Done in {summary['total_sec']:.2f}s.")
    log.close()


if __name__ == "__main__":
    main()
