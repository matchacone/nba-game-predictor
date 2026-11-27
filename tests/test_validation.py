"""Unit tests for expanding-window seasonal CV and probability evaluation metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.models.validation import (
    add_mean_summary_row,
    compute_ece,
    evaluate_predictions,
    get_expanding_season_folds,
)


def _make_multi_season_df() -> pd.DataFrame:
    rows = []
    seasons = [
        ("2021-22", "2021-10-20", False),  # warm-up row -> must be filtered out
        ("2021-22", "2022-01-10", True),
        ("2022-23", "2023-01-10", True),
        ("2023-24", "2024-01-10", True),
        ("2024-25", "2025-01-10", True),
        ("2025-26", "2026-01-10", True),
        ("2026-27", "2026-11-15", True),
    ]
    for i, (s, d, full) in enumerate(seasons):
        rows.append(
            {
                "game_key": f"{d}_BOS_LAL",
                "season": s,
                "game_date_et": d,
                "has_full_window": full,
                "y_q1_home_win": i % 2,
            }
        )
    return pd.DataFrame(rows)


def test_expanding_folds_filter_and_strict_chronology():
    df = _make_multi_season_df()
    folds = get_expanding_season_folds(df, include_holdout=True)

    assert [f.val_season for f in folds] == ["2023-24", "2024-25", "2025-26", "2026-27"]
    # Fold 1 trains on 2021-22 (1 full-window row) + 2022-23 (1 row) = 2 rows
    assert len(folds[0].train_df) == 2
    assert len(folds[3].train_df) == 5
    for f in folds:
        assert f.train_df["game_date_et"].max() < f.val_df["game_date_et"].min()


def test_expanding_folds_catches_temporal_leakage():
    df = pd.DataFrame(
        [
            {"game_key": "g1", "season": "2022-23", "game_date_et": "2024-02-01", "has_full_window": True},
            {"game_key": "g2", "season": "2023-24", "game_date_et": "2024-01-15", "has_full_window": True},
        ]
    )
    with pytest.raises(AssertionError, match="Temporal leakage"):
        get_expanding_season_folds(df, val_seasons=("2023-24",))


def test_metrics_perfect_constant_and_miscalibrated():
    y = np.array([0, 0, 1, 1], dtype=int)

    # Perfect predictions (clipped to 1e-6 / 1-1e-6)
    perf = evaluate_predictions(y, y.astype(float), base_prob=0.5)
    assert perf["brier"] < 1e-10
    assert math.isclose(perf["brier_skill_pct"], 100.0, rel_tol=1e-6)
    assert perf["roc_auc"] == 1.0
    assert perf["ece"] < 1e-5

    # Constant base-rate predictions -> 0% skill, 0 ECE
    const = evaluate_predictions(y, np.full(4, 0.5), base_prob=0.5)
    assert math.isclose(const["brier_skill_pct"], 0.0, abs_tol=1e-9)
    assert math.isclose(const["ece"], 0.0, abs_tol=1e-9)

    # Miscalibrated predictions (always 0.9 when actual rate is 0.5 -> ECE == 0.40)
    bad = evaluate_predictions(y, np.full(4, 0.9), base_prob=0.5)
    assert math.isclose(compute_ece(y, np.full(4, 0.9)), 0.4, abs_tol=1e-9)
    assert bad["brier_skill_pct"] < 0.0


def test_add_mean_summary_row():
    df = pd.DataFrame(
        [
            {"target": "y_q1_home_win", "n_games": 100, "brier": 0.20, "ece": 0.02},
            {"target": "y_q2_two_plus_dd", "n_games": 100, "brier": 0.24, "ece": 0.04},
        ]
    )
    out = add_mean_summary_row(df)
    assert len(out) == 3
    last = out.iloc[-1]
    assert last["target"] == "MEAN_Q1_Q10"
    assert math.isclose(last["brier"], 0.22, rel_tol=1e-9)
    assert math.isclose(last["ece"], 0.03, rel_tol=1e-9)
