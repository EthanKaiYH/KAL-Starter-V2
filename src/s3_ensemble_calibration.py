"""S3: Heterogeneous model families + SLSQP non-negative weighting + calibration comparison."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit as sp_logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import xgboost as xgb

from src.s0_baseline import build_fold_matrices
from src.utils_io import (
    Tee,
    load_competition_data,
    load_config,
    make_cv_splitter,
    resolve_path,
    score_binary,
    verify_fold_alignment,
)


def _clip_prob(p: np.ndarray) -> np.ndarray:
    return np.clip(p, 1e-6, 1.0 - 1e-6)


def fit_nonneg_weights(oof_mat: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit non-negative weights summing to 1 minimizing LogLoss via SLSQP."""
    m = oof_mat.shape[1]
    w0 = np.full(m, 1.0 / m, dtype=np.float64)

    def _loss(w: np.ndarray) -> float:
        p = _clip_prob(oof_mat @ w)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize(
        _loss,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"maxiter": 300, "ftol": 1e-9},
    )
    w = np.maximum(res.x, 0.0)
    return w / np.sum(w)


def _build_linear_prep(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols))
    return ColumnTransformer(transformers)


def train_single_model(
    name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    feature_cols: list[str],
    num_cols: list[str],
    cat_cols: list[str],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train one model family across all frozen folds."""
    t0 = time.perf_counter()
    oof = np.empty(len(train_df), dtype=np.float64)
    test_folds = np.zeros((len(folds), len(test_df)), dtype=np.float64)
    models_cfg = cfg["models"]

    for f, (tr_idx, va_idx) in enumerate(folds):
        if name == "lgb":
            x_tr, x_va, x_te = build_fold_matrices(train_df, tr_idx, va_idx, feature_cols, num_cols, cat_cols, test_df)
            m = lgb.LGBMClassifier(**dict(models_cfg.get("lgb_params", {})))
            m.fit(x_tr, y[tr_idx])
            oof[va_idx] = m.predict_proba(x_va)[:, 1]
            test_folds[f] = m.predict_proba(x_te)[:, 1]

        elif name == "cat":
            x_tr, x_va, x_te = build_fold_matrices(train_df, tr_idx, va_idx, feature_cols, num_cols, cat_cols, test_df)
            params = dict(models_cfg.get("cat_params", {}))
            m = CatBoostClassifier(**params)
            m.fit(x_tr, y[tr_idx], eval_set=(x_va, y[va_idx]), early_stopping_rounds=50, verbose=False)
            oof[va_idx] = m.predict_proba(x_va)[:, 1]
            test_folds[f] = m.predict_proba(x_te)[:, 1]

        elif name == "xgb":
            x_tr, x_va, x_te = build_fold_matrices(train_df, tr_idx, va_idx, feature_cols, num_cols, cat_cols, test_df)
            params = dict(models_cfg.get("xgb_params", {}))
            m = xgb.XGBClassifier(**params, early_stopping_rounds=50)
            m.fit(x_tr, y[tr_idx], eval_set=[(x_va, y[va_idx])], verbose=False)
            oof[va_idx] = m.predict_proba(x_va)[:, 1]
            test_folds[f] = m.predict_proba(x_te)[:, 1]

        elif name == "lr":
            prep = _build_linear_prep(num_cols, cat_cols)
            x_tr = prep.fit_transform(train_df.iloc[tr_idx][feature_cols])
            x_va = prep.transform(train_df.iloc[va_idx][feature_cols])
            x_te = prep.transform(test_df[feature_cols])
            m = LogisticRegression(**dict(models_cfg.get("lr_params", {})))
            m.fit(x_tr, y[tr_idx])
            oof[va_idx] = m.predict_proba(x_va)[:, 1]
            test_folds[f] = m.predict_proba(x_te)[:, 1]

        elif name == "mlp":
            prep = _build_linear_prep(num_cols, cat_cols)
            x_tr = prep.fit_transform(train_df.iloc[tr_idx][feature_cols])
            x_va = prep.transform(train_df.iloc[va_idx][feature_cols])
            x_te = prep.transform(test_df[feature_cols])
            mlp_cfg = dict(models_cfg.get("mlp_params", {}))
            hidden = tuple(mlp_cfg.get("hidden_dims", [256, 256]))
            max_iter = int(mlp_cfg.get("epochs", 15))
            seed = int(mlp_cfg.get("random_state", 42))
            m = MLPClassifier(hidden_layer_sizes=hidden, max_iter=max_iter, random_state=seed, early_stopping=True)
            m.fit(x_tr, y[tr_idx])
            oof[va_idx] = m.predict_proba(x_va)[:, 1]
            test_folds[f] = m.predict_proba(x_te)[:, 1]

        else:
            raise ValueError(f"Unknown model family: {name}")

    return oof, test_folds.mean(axis=0), time.perf_counter() - t0


def oof_calibrate(
    oof_raw: np.ndarray,
    test_raw: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold Platt scaling or Isotonic calibration."""
    oof_cal = np.empty_like(oof_raw)
    test_cal_folds = np.zeros((len(folds), len(test_raw)), dtype=np.float64)

    for f, (tr_idx, va_idx) in enumerate(folds):
        if method == "platt":
            lr = LogisticRegression(C=1e6, max_iter=500)
            lr.fit(sp_logit(_clip_prob(oof_raw[tr_idx])).reshape(-1, 1), y[tr_idx])
            oof_cal[va_idx] = lr.predict_proba(sp_logit(_clip_prob(oof_raw[va_idx])).reshape(-1, 1))[:, 1]
            test_cal_folds[f] = lr.predict_proba(sp_logit(_clip_prob(test_raw)).reshape(-1, 1))[:, 1]
        elif method == "isotonic":
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(oof_raw[tr_idx], y[tr_idx])
            oof_cal[va_idx] = iso.transform(oof_raw[va_idx])
            test_cal_folds[f] = iso.transform(test_raw)
        else:
            raise ValueError(f"Unknown calibration method: {method}")

    return oof_cal, test_cal_folds.mean(axis=0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="KAL V2.0 S3 Ensemble & Calibration")
    parser.add_argument("--config", required=True, help="Path to competition YAML config")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    cache_dir = resolve_path(cfg, cfg["paths"]["cache_dir"])
    oof_dir = resolve_path(cfg, cfg["paths"]["oof_dir"])
    test_dir = resolve_path(cfg, cfg["paths"]["test_preds_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    log = Tee(cache_dir / "s3_ensemble.log")
    train_df, test_df, _, y, feature_cols, num_cols, cat_cols = load_competition_data(cfg)
    id_col = cfg["data"]["id_column"]
    splitter = make_cv_splitter(cfg)
    folds = list(splitter.split(train_df, y))
    fold_id = np.empty(len(train_df), dtype=np.int64)
    for f, (_, va_idx) in enumerate(folds):
        fold_id[va_idx] = f

    s0_df = pd.read_parquet(oof_dir / "oof_s0_baseline.parquet")
    verify_fold_alignment(s0_df, train_df[id_col].to_numpy(), fold_id, id_col=id_col)

    enabled = list(cfg["models"].get("enabled", ["lgb", "cat", "xgb", "lr", "mlp"]))
    oof_dict: dict[str, np.ndarray] = {}
    test_dict: dict[str, np.ndarray] = {}
    model_metrics: dict[str, Any] = {}

    for name in enabled:
        oof_p, test_p, sec = train_single_model(name, train_df, test_df, y, folds, feature_cols, num_cols, cat_cols, cfg)
        oof_dict[name] = oof_p
        test_dict[name] = test_p
        m = score_binary(y, oof_p)
        m["train_sec"] = sec
        model_metrics[name] = m
        log.log(f"[S3] Model {name}: AUC={m['roc_auc']:.8f} | Brier={m['brier_score']:.8f} | LogLoss={m['log_loss']:.8f} ({sec:.2f}s)")

        pd.DataFrame({id_col: train_df[id_col], "target": y, "fold_id": fold_id, "pred": oof_p}).to_parquet(
            oof_dir / f"oof_{name}.parquet", index=False
        )
        pd.DataFrame({id_col: test_df[id_col], "pred": test_p}).to_parquet(
            test_dir / f"test_{name}.parquet", index=False
        )

    oof_mat = np.column_stack([oof_dict[n] for n in enabled])
    test_mat = np.column_stack([test_dict[n] for n in enabled])

    # Simple Mean vs SLSQP Non-Negative Weighted
    oof_mean = oof_mat.mean(axis=1)
    test_mean = test_mat.mean(axis=1)
    weights = fit_nonneg_weights(oof_mat, y)
    oof_weighted = oof_mat @ weights
    test_weighted = test_mat @ weights

    ens_metrics = {
        "simple_mean": score_binary(y, oof_mean),
        "weighted_raw": score_binary(y, oof_weighted),
        "weights": {n: float(w) for n, w in zip(enabled, weights)},
    }
    log.log(f"[S3] Simple Mean AUC: {ens_metrics['simple_mean']['roc_auc']:.8f}")
    log.log(f"[S3] Weighted Raw AUC: {ens_metrics['weighted_raw']['roc_auc']:.8f} | Weights: {ens_metrics['weights']}")

    # Calibration comparison on weighted_raw
    oof_platt, test_platt = oof_calibrate(oof_weighted, test_weighted, y, folds, "platt")
    oof_iso, test_iso = oof_calibrate(oof_weighted, test_weighted, y, folds, "isotonic")
    cal_metrics = {
        "raw": score_binary(y, oof_weighted),
        "platt": score_binary(y, oof_platt),
        "isotonic": score_binary(y, oof_iso),
    }
    log.log(f"[S3] Calibration LogLoss -> Raw: {cal_metrics['raw']['log_loss']:.8f} | Platt: {cal_metrics['platt']['log_loss']:.8f} | Isotonic: {cal_metrics['isotonic']['log_loss']:.8f}")

    pd.DataFrame({id_col: train_df[id_col], "target": y, "fold_id": fold_id, "pred": oof_weighted}).to_parquet(
        oof_dir / "oof_ensemble_weighted.parquet", index=False
    )
    pd.DataFrame({id_col: test_df[id_col], "pred": test_weighted}).to_parquet(
        test_dir / "test_ensemble_weighted.parquet", index=False
    )

    summary = {
        "stage": "S3",
        "models": model_metrics,
        "ensemble": ens_metrics,
        "calibration": cal_metrics,
        "total_sec": time.perf_counter() - t0,
    }
    (cache_dir / "s3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.log(f"[S3] Done in {summary['total_sec']:.2f}s.")
    log.close()


if __name__ == "__main__":
    main()
