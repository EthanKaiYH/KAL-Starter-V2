"""Unified I/O, SHA-256 verification, CV splitting, fold alignment, and fast metrics."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import rankdata
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold


class Tee:
    """Duplicate stdout to a log file."""

    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = log_path.open("w", encoding="utf-8")

    def log(self, msg: str = "") -> None:
        print(msg, flush=True)
        self._file.write(msg + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML competition config and attach resolved project_root."""
    p = Path(config_path).resolve()
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(p)
    # Assume config lives in <project_root>/configs/<name>.yaml
    cfg["_project_root"] = str(p.parent.parent)
    return cfg


def resolve_path(cfg: dict[str, Any], rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to project_root unless already absolute."""
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return Path(cfg["_project_root"]) / p


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str) -> bool:
    """Verify file SHA-256 if expected is non-empty."""
    if not expected:
        return True
    actual = compute_sha256(path)
    if actual.lower() != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return True


def encode_target(series: pd.Series, label_map: dict[Any, Any] | None) -> np.ndarray:
    """Encode target column using label_map if provided, else cast to int/float."""
    if label_map:
        mapped = series.map(label_map)
        if mapped.isna().any():
            unmapped = series[mapped.isna()].unique().tolist()
            raise ValueError(f"Unmapped target values: {unmapped}")
        return mapped.to_numpy(dtype=np.int64)
    return series.to_numpy()


def load_competition_data(
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, list[str], list[str], list[str]]:
    """Load train, test, sample_submission, verify checksums, and resolve feature columns."""
    data_cfg = cfg["data"]
    train_path = resolve_path(cfg, data_cfg["train_path"])
    test_path = resolve_path(cfg, data_cfg["test_path"])
    sub_path = resolve_path(cfg, data_cfg["sample_submission_path"])

    expected = data_cfg.get("expected_sha256", {}) or {}
    verify_sha256(train_path, expected.get("train", ""))
    verify_sha256(test_path, expected.get("test", ""))
    verify_sha256(sub_path, expected.get("sample_submission", ""))

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    sub_df = pd.read_csv(sub_path)

    id_col = data_cfg["id_column"]
    target_col = data_cfg["target_column"]
    drop_cols = set(data_cfg.get("drop_columns", []) or []) | {id_col, target_col}

    y = encode_target(train_df[target_col], data_cfg.get("label_map"))
    feature_cols = [c for c in train_df.columns if c not in drop_cols]

    cat_cols = [
        c for c in feature_cols
        if pd.api.types.is_object_dtype(train_df[c])
        or pd.api.types.is_string_dtype(train_df[c])
        or isinstance(train_df[c].dtype, pd.CategoricalDtype)
    ]
    num_cols = [c for c in feature_cols if c not in set(cat_cols)]

    return train_df, test_df, sub_df, y, feature_cols, num_cols, cat_cols


def make_cv_splitter(cfg: dict[str, Any]):
    """Create the frozen CV splitter from config."""
    cv_cfg = cfg["cv"]
    splitter_name = cv_cfg.get("splitter", "StratifiedKFold")
    n_splits = int(cv_cfg.get("n_splits", 5))
    shuffle = bool(cv_cfg.get("shuffle", True))
    random_state = int(cv_cfg.get("random_state", 42)) if shuffle else None

    if splitter_name == "StratifiedKFold":
        return StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    if splitter_name == "KFold":
        return KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    raise ValueError(f"Unsupported CV splitter: {splitter_name}")


def verify_fold_alignment(
    oof_df: pd.DataFrame,
    train_ids: np.ndarray | pd.Series,
    expected_fold_ids: np.ndarray,
    id_col: str = "id",
) -> None:
    """Hard-check that OOF dataframe matches train IDs and fold assignments."""
    if len(oof_df) != len(train_ids):
        raise ValueError(f"OOF length {len(oof_df)} != train length {len(train_ids)}")
    if id_col in oof_df.columns and not np.array_equal(oof_df[id_col].to_numpy(), np.asarray(train_ids)):
        raise ValueError(f"OOF {id_col} order does not match train {id_col}")
    if "fold_id" in oof_df.columns and not np.array_equal(oof_df["fold_id"].to_numpy(), expected_fold_ids):
        raise ValueError("OOF fold_id does not match frozen CV fold_id")


def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Fast rank-based ROC-AUC."""
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(p, method="average")
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def score_binary(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Compute ROC-AUC, Brier Score, and LogLoss."""
    p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "brier_score": float(brier_score_loss(y, p_clip)),
        "log_loss": float(log_loss(y, p_clip)),
    }


def stratified_bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    n_iter: int = 2000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> dict[str, dict[str, float]]:
    """Stratified bootstrap confidence intervals for binary classification metrics."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    aucs = np.empty(n_iter, dtype=np.float64)
    briers = np.empty(n_iter, dtype=np.float64)
    losses = np.empty(n_iter, dtype=np.float64)

    p_clip = np.clip(p, 1e-15, 1.0 - 1e-15)
    for i in range(n_iter):
        s_pos = pos_idx[rng.integers(0, n_pos, size=n_pos)]
        s_neg = neg_idx[rng.integers(0, n_neg, size=n_neg)]
        idx = np.concatenate([s_pos, s_neg])
        yi = y[idx]
        pi = p_clip[idx]
        aucs[i] = fast_auc(yi, pi)
        briers[i] = float(np.mean((pi - yi) ** 2))
        losses[i] = float(-np.mean(yi * np.log(pi) + (1.0 - yi) * np.log(1.0 - pi)))

    alpha = (1.0 - confidence_level) / 2.0
    qs = [alpha * 100.0, (1.0 - alpha) * 100.0]

    def _ci(arr: np.ndarray) -> dict[str, float]:
        lo, hi = np.percentile(arr, qs)
        return {"mean": float(np.mean(arr)), "ci_low": float(lo), "ci_high": float(hi)}

    return {
        "roc_auc": _ci(aucs),
        "brier_score": _ci(briers),
        "log_loss": _ci(losses),
    }
