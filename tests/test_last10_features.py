"""Unit tests for leak-free rolling last-N matchup features and train/serve parity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.last10 import (
    FEATURE_COLUMNS,
    METADATA_COLUMNS,
    build_historical_last10_features,
    build_matchup_last10_features,
)
from src.transform.team_recent import build_team_game_logs


def _make_synthetic_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a 5-game synthetic history between BOS, LAL, and NYK."""
    games = [
        # (date, home, away, h_pts, a_pts, h_q1, a_q1, h_bn, a_bn, h_tov, a_tov, h_pf, a_pf, h_max, a_max, h_3m, a_3m, h_dd, a_dd, q6)
        ("2026-11-01", "BOS", "LAL", 110, 100, 28, 24, 30, 20, 10, 14, 18, 22, 32, 26, 5, 2, 1, 1, 0),
        ("2026-11-03", "LAL", "NYK", 120, 118, 30, 29, 36, 28, 12, 11, 20, 19, 35, 31, 6, 4, 2, 1, 1),
        ("2026-11-05", "BOS", "NYK", 104, 108, 22, 27, 24, 34, 15, 9, 21, 17, 25, 29, 3, 5, 0, 1, 1),
        ("2026-11-07", "BOS", "LAL", 115, 111, 29, 26, 32, 26, 11, 13, 19, 20, 31, 28, 4, 3, 1, 1, 1),
        # Extreme outlier future game (must NEVER leak backward into 2026-11-07!)
        ("2026-11-09", "LAL", "BOS", 210, 80, 60, 10, 99, 5, 2, 35, 5, 40, 85, 12, 18, 0, 5, 0, 0),
    ]

    gm_rows = []
    tb_rows = []
    pb_rows = []
    for (
        gdate,
        h,
        a,
        h_pts,
        a_pts,
        h_q1,
        a_q1,
        h_bn,
        a_bn,
        h_tov,
        a_tov,
        h_pf,
        a_pf,
        h_max,
        a_max,
        h_3m,
        a_3m,
        h_dd,
        a_dd,
        q6,
    ) in games:
        gkey = f"{gdate}_{h}_{a}"
        loser_max = a_max if h_pts > a_pts else h_max
        gm_rows.append(
            {
                "game_key": gkey,
                "nba_game_id": f"00226{gdate[-2:]}000",
                "season": "2026-27",
                "season_type": "regular",
                "game_date_et": gdate,
                "home_team": h,
                "away_team": a,
                "home_pts": h_pts,
                "away_pts": a_pts,
                "home_q1_pts": h_q1,
                "away_q1_pts": a_q1,
                "is_overtime": False,
                "dd_player_count": h_dd + a_dd,
                "home_bench_pts": h_bn,
                "away_bench_pts": a_bn,
                "home_tov": h_tov,
                "away_tov": a_tov,
                "home_pf": h_pf,
                "away_pf": a_pf,
                "q4_max_home_margin": 6 if q6 else 12,
                "q4_min_home_margin": -2 if q6 else 2,
                "max_player_pts": max(h_max, a_max),
                "max_player_fg3m": max(h_3m, a_3m),
                "loser_max_player_pts": loser_max,
                "y_q1_home_win": int(h_pts > a_pts),
                "y_q2_two_plus_dd": int(h_dd + a_dd >= 2),
                "y_q3_home_bench_more": int(h_bn > a_bn),
                "y_q4_home_more_tov": int(h_tov > a_tov),
                "y_q5_home_more_pf": int(h_pf > a_pf),
                "y_q6_both_lead_q4": q6,
                "y_q7_both_q1_25plus": int(h_q1 >= 25 and a_q1 >= 25),
                "y_q8_any_30plus": int(max(h_max, a_max) >= 30),
                "y_q9_any_5plus_3pm": int(max(h_3m, a_3m) >= 5),
                "y_q10_loser_25plus": int(loser_max >= 25),
            }
        )
        tb_rows.extend(
            [
                {
                    "game_key": gkey,
                    "game_date_et": gdate,
                    "season": "2026-27",
                    "team": h,
                    "opponent": a,
                    "is_home": True,
                    "pts": h_pts,
                    "opp_pts": a_pts,
                    "q1_pts": h_q1,
                    "bench_pts": h_bn,
                    "bench_min": 80.0,
                    "tov": h_tov,
                    "pf": h_pf,
                    "possessions_est": 98.0,
                },
                {
                    "game_key": gkey,
                    "game_date_et": gdate,
                    "season": "2026-27",
                    "team": a,
                    "opponent": h,
                    "is_home": False,
                    "pts": a_pts,
                    "opp_pts": h_pts,
                    "q1_pts": a_q1,
                    "bench_pts": a_bn,
                    "bench_min": 76.0,
                    "tov": a_tov,
                    "pf": a_pf,
                    "possessions_est": 96.0,
                },
            ]
        )
        # Create player_box rows yielding exact team_dd_count, team_max_pts, team_max_fg3m
        for team, max_pts, max_3m, dd_cnt in ((h, h_max, h_3m, h_dd), (a, a_max, a_3m, a_dd)):
            pb_rows.append(
                {
                    "game_key": gkey,
                    "team": team,
                    "pts": max_pts,
                    "fg3m": max_3m,
                    "is_double_double": dd_cnt >= 1,
                }
            )
            for extra in range(max(0, dd_cnt - 1)):
                pb_rows.append(
                    {
                        "game_key": gkey,
                        "team": team,
                        "pts": 12 + extra,
                        "fg3m": 0,
                        "is_double_double": True,
                    }
                )

    return pd.DataFrame(gm_rows), pd.DataFrame(tb_rows), pd.DataFrame(pb_rows)


def test_rolling_window_strictly_pre_game_and_interactions():
    gm, tb, pb = _make_synthetic_dataset()
    feats = build_historical_last10_features(gm, tb, pb, window=2)

    assert len(feats) == len(gm)
    assert all(c in feats.columns for c in METADATA_COLUMNS + FEATURE_COLUMNS)

    # First game ever: 0 prior games -> NaN rolling stats, has_full_window == False
    g0 = feats[feats["game_key"] == "2026-11-01_BOS_LAL"].iloc[0]
    assert g0["h_games_in_window"] == 0
    assert g0["a_games_in_window"] == 0
    assert not g0["has_full_window"]
    assert pd.isna(g0["h_avg_pts"])

    # Game 4 (2026-11-07 BOS vs LAL): both teams have exactly 2 prior games!
    # BOS prior 2 games: 110 pts (W, margin +10, max 32, 3m 5), 104 pts (L, margin -4, max 25, 3m 3)
    # LAL prior 2 games: 100 pts (L, margin -10, max 26, 3m 2), 120 pts (W, margin +2, max 35, 3m 6)
    g3 = feats[feats["game_key"] == "2026-11-07_BOS_LAL"].iloc[0]
    assert g3["h_games_in_window"] == 2
    assert g3["a_games_in_window"] == 2
    assert bool(g3["has_full_window"]) is True
    assert np.isclose(g3["h_avg_pts"], 107.0)
    assert np.isclose(g3["a_avg_pts"], 110.0)
    assert np.isclose(g3["h_avg_margin"], 3.0)
    assert np.isclose(g3["a_avg_margin"], -4.0)
    assert np.isclose(g3["diff_avg_margin"], 7.0)
    assert np.isclose(g3["abs_diff_margin"], 7.0)
    # Q8 independence formula: BOS 30+ rate = 0.5, LAL 30+ rate = 0.5 -> 1 - 0.5*0.5 = 0.75
    assert np.isclose(g3["indep_p_any_30plus"], 0.75)
    # Q9 independence formula: BOS 5+ 3PM rate = 0.5, LAL 5+ 3PM rate = 0.5 -> 0.75
    assert np.isclose(g3["indep_p_any_5plus_3pm"], 0.75)
    # Zero NaNs across all feature columns when window is full
    assert feats.loc[feats["has_full_window"], FEATURE_COLUMNS].isna().sum().sum() == 0


def test_future_truncation_zero_leakage():
    """Truncating future games must leave features on earlier dates bit-for-bit identical."""
    gm, tb, pb = _make_synthetic_dataset()
    cutoff = "2026-11-07"

    full_feats = build_historical_last10_features(gm, tb, pb, window=2)
    trunc_feats = build_historical_last10_features(
        gm[gm["game_date_et"] <= cutoff].copy(),
        tb[tb["game_date_et"] <= cutoff].copy(),
        pb[pb["game_key"].isin(gm[gm["game_date_et"] <= cutoff]["game_key"])].copy(),
        window=2,
    )

    f_full = full_feats[full_feats["game_date_et"] <= cutoff].reset_index(drop=True)
    f_trunc = trunc_feats.reset_index(drop=True)

    pd.testing.assert_frame_equal(
        f_full[METADATA_COLUMNS + FEATURE_COLUMNS],
        f_trunc[METADATA_COLUMNS + FEATURE_COLUMNS],
        check_exact=False,
        atol=1e-12,
    )


def test_train_serve_feature_parity():
    """build_matchup_last10_features must match build_historical_last10_features exactly."""
    gm, tb, pb = _make_synthetic_dataset()
    hist_feats = build_historical_last10_features(gm, tb, pb, window=2)
    team_logs = build_team_game_logs(gm, tb, pb)

    matchups = gm[["game_key", "nba_game_id", "season", "season_type", "game_date_et", "home_team", "away_team"]].copy()
    served_feats = build_matchup_last10_features(matchups, team_logs, window=2)

    pd.testing.assert_frame_equal(
        hist_feats[METADATA_COLUMNS + FEATURE_COLUMNS],
        served_feats[METADATA_COLUMNS + FEATURE_COLUMNS],
        check_exact=False,
        atol=1e-10,
    )
