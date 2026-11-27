"""Chronological expanding-window cross-validation and probability metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

DEFAULT_CV_SEASONS: tuple[str, ...] = ("2023-24", "2024-25", "2025-26")
HOLDOUT_SEASON: str = "2026-27"


@dataclass(frozen=True)
class SeasonFold:
    """One chronological train/validation split for a single validation season."""

    val_season: str
    train_df: pd.DataFrame
    val_df: pd.DataFrame


def get_expanding_season_folds(
    df: pd.DataFrame,
    *,
    val_seasons: tuple[str, ...] = DEFAULT_CV_SEASONS,
    include_holdout: bool = False,
    holdout_season: str = HOLDOUT_SEASON,
) -> list[SeasonFold]:
    """Build strictly chronological expanding-window seasonal CV splits.

    Filters to `has_full_window == True`, sorts by `(game_date_et, game_key)`,
    and asserts `max(train.game_date_et) < min(val.game_date_et)` for every fold.
    """
    if "has_full_window" in df.columns:
        full = df[df["has_full_window"]].copy()
    else:
        full = df.copy()

    full = full.sort_values(["game_date_et", "game_key"], kind="mergesort").reset_index(drop=True)

    target_seasons = list(val_seasons)
    if include_holdout and holdout_season not in target_seasons:
        target_seasons.append(holdout_season)

    folds: list[SeasonFold] = []
    for val_s in target_seasons:
        train_df = full[full["season"] < val_s].copy()
        val_df = full[full["season"] == val_s].copy()
        if train_df.empty or val_df.empty:
            continue
        max_train_date = str(train_df["game_date_et"].max())
        min_val_date = str(val_df["game_date_et"].min())
        assert max_train_date < min_val_date, (
            f"Temporal leakage in fold {val_s}: "
            f"max train date {max_train_date} >= min val date {min_val_date}"
        )
        folds.append(SeasonFold(val_season=val_s, train_df=train_df, val_df=val_df))
    return folds


def compute_ece(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error across `n_bins` equal-width probability bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(yt)
    if n == 0:
        return float("nan")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(yp[mask].mean()) - float(yt[mask].mean()))
    return float(ece)


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    base_prob: np.ndarray | pd.Series | float,
) -> dict[str, float]:
    """Compute Brier, Brier Skill (%), Log Loss, ROC-AUC, and 10-bin ECE."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pb = np.broadcast_to(np.asarray(base_prob, dtype=np.float64), yt.shape)
    pb = np.clip(pb, 1e-6, 1.0 - 1e-6)

    brier = float(brier_score_loss(yt, yp))
    base_brier = float(brier_score_loss(yt, pb))
    brier_skill_pct = 100.0 * (1.0 - brier / base_brier) if base_brier > 0.0 else 0.0

    ll = float(log_loss(yt, yp, labels=[0, 1]))
    base_ll = float(log_loss(yt, pb, labels=[0, 1]))
    auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) == 2 else float("nan")
    ece = compute_ece(yt, yp, n_bins=10)

    return {
        "n_games": int(len(yt)),
        "base_brier": base_brier,
        "brier": brier,
        "brier_skill_pct": brier_skill_pct,
        "base_log_loss": base_ll,
        "log_loss": ll,
        "roc_auc": auc,
        "ece": ece,
    }


def add_mean_summary_row(metrics_df: pd.DataFrame, label: str = "MEAN_Q1_Q10") -> pd.DataFrame:
    """Append a macro-average summary row across all target rows."""
    if metrics_df.empty:
        return metrics_df
    num_cols = [c for c in metrics_df.columns if c not in {"target", "season", "split"}]
    mean_vals: dict[str, object] = {"target": label}
    for col in num_cols:
        if col == "n_games":
            mean_vals[col] = int(metrics_df[col].iloc[0])
        else:
            mean_vals[col] = float(metrics_df[col].mean())
    for col in ("season", "split"):
        if col in metrics_df.columns:
            mean_vals[col] = metrics_df[col].iloc[0]
    return pd.concat([metrics_df, pd.DataFrame([mean_vals])], ignore_index=True)
