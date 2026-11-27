"""Tests for registry, two-stage pipeline, backtest, persistence, and predict plumbing.

Uses a tiny dummy binary model (`_StubMeanModel`) so the full orchestration stack is
verified independently of `TargetLogRegModel` (which is tested in `test_logreg_model.py`).
"""

from __future__ import annotations

from datetime import date, timedelta
import math
from pathlib import Path

import numpy as np
import pandas as pd

from config import TARGET_LABEL_COLUMNS
from src.features.last10 import FEATURE_COLUMNS
from src.models.pipeline import MultiTargetModelPipeline
from src.models.predict import blend_log_odds, parse_matchups_arg, predict_upcoming
from src.models.registry import (
    Q1_STACK_FEATURE_COLUMNS,
    STAGE1_TARGETS,
    STAGE2_TARGETS,
    TARGET_FEATURE_GROUPS,
    add_q1_stack_features,
    target_to_prob_col,
)
from src.models.train import load_model_bundle, run_backtest, train_and_save


class _StubMeanModel:
    """Minimal picklable binary model for testing pipeline/train/predict plumbing."""

    def __init__(self, target_col: str, feature_cols: list[str], *, c_reg: float = 0.2) -> None:
        self.target_col = target_col
        self.feature_cols = list(feature_cols)
        self.c_reg = c_reg
        self.prob_: float = 0.5
        self.seen_max_date_: str = ""

    def fit(self, train_df: pd.DataFrame) -> _StubMeanModel:
        # Ensure all requested features exist in train_df
        _ = train_df[self.feature_cols]
        self.prob_ = float(np.clip(train_df[self.target_col].mean(), 0.05, 0.95))
        if "game_date_et" in train_df.columns:
            self.seen_max_date_ = str(train_df["game_date_et"].max())
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        _ = df[self.feature_cols]
        return np.full(len(df), self.prob_, dtype=np.float64)


def _make_synthetic_features_df(n_per_season: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    seasons = [
        ("2021-22", "2022-01-01"),
        ("2022-23", "2023-01-01"),
        ("2023-24", "2024-01-01"),
        ("2024-25", "2025-01-01"),
        ("2025-26", "2026-01-01"),
        ("2026-27", "2026-11-01"),
    ]
    rows = []
    for season, start in seasons:
        base_dt = date.fromisoformat(start)
        for i in range(n_per_season):
            gdate = (base_dt + timedelta(days=i)).isoformat()
            home = "BOS" if i % 2 == 0 else "LAL"
            away = "LAL" if i % 2 == 0 else "BOS"
            row: dict[str, object] = {
                "game_key": f"{gdate}_{home}_{away}",
                "nba_game_id": f"002{season[:2]}{i:05d}",
                "season": season,
                "season_type": "regular",
                "game_date_et": gdate,
                "home_team": home,
                "away_team": away,
                "h_games_in_window": 10,
                "a_games_in_window": 10,
                "has_full_window": True,
            }
            for col in FEATURE_COLUMNS:
                row[col] = float(rng.uniform(0.2, 0.8)) if "rate" in col else float(rng.normal(20.0, 5.0))
            for t_idx, t in enumerate(TARGET_LABEL_COLUMNS):
                row[t] = int((i + t_idx) % 2)
            rows.append(row)
    return pd.DataFrame(rows)


def test_registry_feature_groups_cover_all_targets_with_valid_columns():
    allowed = set(FEATURE_COLUMNS) | set(Q1_STACK_FEATURE_COLUMNS)
    assert set(TARGET_FEATURE_GROUPS.keys()) == set(TARGET_LABEL_COLUMNS)
    assert set(STAGE1_TARGETS) | set(STAGE2_TARGETS) == set(TARGET_LABEL_COLUMNS)
    assert set(STAGE1_TARGETS).isdisjoint(set(STAGE2_TARGETS))

    for target, cols in TARGET_FEATURE_GROUPS.items():
        assert len(cols) > 0, f"{target} has empty feature list"
        unknown = [c for c in cols if c not in allowed]
        assert not unknown, f"{target} references unknown features: {unknown}"


def test_add_q1_stack_features_math():
    df = pd.DataFrame(
        [
            {
                "h_q10_team_25plus_rate": 0.8,
                "a_q10_team_25plus_rate": 0.4,
                "h_avg_team_max_pts": 30.0,
                "a_avg_team_max_pts": 20.0,
            }
        ]
    )
    out = add_q1_stack_features(df, np.array([0.75]))
    assert math.isclose(out["stack_q1_closeness"].iloc[0], 0.25, rel_tol=1e-9)
    # 0.75 * 0.4 + 0.25 * 0.8 = 0.5
    assert math.isclose(out["stack_q1_exp_loser_25_rate"].iloc[0], 0.5, rel_tol=1e-9)
    # 0.75 * 20 + 0.25 * 30 = 22.5
    assert math.isclose(out["stack_q1_exp_loser_max_pts"].iloc[0], 22.5, rel_tol=1e-9)


def test_backtest_train_and_reload_roundtrip(tmp_path: Path):
    feat_df = _make_synthetic_features_df(n_per_season=25)
    feat_path = tmp_path / "features_last10.parquet"
    feat_df.to_parquet(feat_path, index=False)

    bt = run_backtest(
        features_path=feat_path,
        include_holdout=True,
        output_dir=tmp_path / "models",
        model_factory=_StubMeanModel,
    )
    assert bt["report_path"].exists()
    assert bt["oof_path"].exists()
    assert len(bt["cv_summary"]) == 11  # 10 targets + MEAN_Q1_Q10
    assert len(bt["holdout_summary"]) == 11

    pipe, manifest, latest_dir = train_and_save(
        features_path=feat_path,
        window=10,
        output_root=tmp_path / "models",
        model_factory=_StubMeanModel,
    )
    reloaded, reloaded_manifest = load_model_bundle(latest_dir)
    assert reloaded_manifest["window"] == 10
    assert reloaded_manifest["n_train_games"] == len(feat_df)

    sample = feat_df.tail(5)
    p1 = pipe.predict_proba(sample)
    p2 = reloaded.predict_proba(sample)
    pd.testing.assert_frame_equal(p1, p2, atol=1e-12)
    assert list(p1.columns) == [target_to_prob_col(t) for t in TARGET_LABEL_COLUMNS]


def test_parse_matchups_and_blend_log_odds():
    m = parse_matchups_arg("LAL@BOS, OKC@DEN", game_date_et="2026-11-27")
    assert len(m) == 2
    assert m.iloc[0]["game_key"] == "2026-11-27_BOS_LAL"
    assert m.iloc[1]["game_key"] == "2026-11-27_DEN_OKC"

    # Log-odds blending edge cases
    assert np.allclose(blend_log_odds([0.6, 0.4], [0.8, 0.2], 0.0), [0.6, 0.4])
    assert np.allclose(blend_log_odds([0.6, 0.4], [0.8, 0.2], 1.0), [0.8, 0.2])
    # Symmetric logit midpoint of 0.8 and 0.2 is exactly 0.5
    assert np.allclose(blend_log_odds([0.8], [0.2], 0.5), [0.5])
    # NaN market prob falls back to model prob
    assert np.allclose(blend_log_odds([0.65], [np.nan], 0.5), [0.65])


def test_predict_upcoming_end_to_end_with_stub_model(tmp_path: Path):
    # Train stub model on synthetic features
    feat_df = _make_synthetic_features_df(n_per_season=20)
    feat_path = tmp_path / "features_last10.parquet"
    feat_df.to_parquet(feat_path, index=False)
    _, _, latest_dir = train_and_save(
        features_path=feat_path,
        window=2,
        output_root=tmp_path / "models",
        model_factory=_StubMeanModel,
    )

    # Reuse synthetic history helper from test_last10_features
    from tests.test_last10_features import _make_synthetic_dataset

    gm, tb, pb = _make_synthetic_dataset()
    gm_p = tmp_path / "games_master.parquet"
    tb_p = tmp_path / "team_box.parquet"
    pb_p = tmp_path / "player_box.parquet"
    gm.to_parquet(gm_p, index=False)
    tb.to_parquet(tb_p, index=False)
    pb.to_parquet(pb_p, index=False)

    matchups = parse_matchups_arg("LAL@BOS", game_date_et="2026-11-12")
    matchups["p_fair_home"] = [0.70]

    preds, injuries, written = predict_upcoming(
        model_dir=latest_dir,
        matchups_df=matchups,
        injuries_path=tmp_path / "missing_injuries.parquet",
        master_path=gm_p,
        team_box_path=tb_p,
        player_box_path=pb_p,
        output_dir=tmp_path / "preds",
        market_weight=0.5,
    )
    assert len(preds) == 1
    assert injuries.empty
    assert written["parquet"].exists() and written["csv"].exists()
    assert "p_q1_home_win_model" in preds.columns
    for t in TARGET_LABEL_COLUMNS:
        val = float(preds[target_to_prob_col(t)].iloc[0])
        assert 0.0 < val < 1.0
