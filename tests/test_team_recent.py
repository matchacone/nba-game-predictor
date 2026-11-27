"""Unit tests for last-N games per team extraction and team-perspective orientation."""

import pandas as pd

from src.transform.team_recent import (
    MAX_REST_DAYS,
    build_team_game_logs,
    build_team_recent_tables,
    summarize_team_window,
)


def test_team_recent_perspective_flip_and_last_n():
    gm = pd.DataFrame(
        [
            {
                "game_key": "2026-11-20_BOS_LAL",
                "season_type": "regular",
                "is_overtime": False,
                "dd_player_count": 2,
                "q4_max_home_margin": 8,
                "q4_min_home_margin": -3,
                "max_player_pts": 32,
                "max_player_fg3m": 6,
                "loser_max_player_pts": 27,
                "y_q2_two_plus_dd": 1,
                "y_q6_both_lead_q4": 1,
                "y_q7_both_q1_25plus": 1,
                "y_q8_any_30plus": 1,
                "y_q9_any_5plus_3pm": 1,
                "y_q10_loser_25plus": 1,
            },
            {
                "game_key": "2026-11-22_LAL_BOS",
                "season_type": "regular",
                "is_overtime": False,
                "dd_player_count": 1,
                "q4_max_home_margin": 12,
                "q4_min_home_margin": 2,
                "max_player_pts": 28,
                "max_player_fg3m": 4,
                "loser_max_player_pts": 20,
                "y_q2_two_plus_dd": 0,
                "y_q6_both_lead_q4": 0,
                "y_q7_both_q1_25plus": 0,
                "y_q8_any_30plus": 0,
                "y_q9_any_5plus_3pm": 0,
                "y_q10_loser_25plus": 0,
            },
        ]
    )

    tb = pd.DataFrame(
        [
            # Game 1: BOS (home) beats LAL (away) 115-110, LAL bench outscores BOS bench (40 vs 25)
            {
                "game_key": "2026-11-20_BOS_LAL",
                "game_date_et": "2026-11-20",
                "season": "2026-27",
                "team": "BOS",
                "opponent": "LAL",
                "is_home": True,
                "pts": 115,
                "opp_pts": 110,
                "q1_pts": 30,
                "bench_pts": 25,
                "bench_min": 80.0,
                "tov": 10,
                "pf": 18,
                "possessions_est": 98.0,
            },
            {
                "game_key": "2026-11-20_BOS_LAL",
                "game_date_et": "2026-11-20",
                "season": "2026-27",
                "team": "LAL",
                "opponent": "BOS",
                "is_home": False,
                "pts": 110,
                "opp_pts": 115,
                "q1_pts": 28,
                "bench_pts": 40,
                "bench_min": 85.0,
                "tov": 14,
                "pf": 22,
                "possessions_est": 99.0,
            },
            # Game 2: LAL (home) beats BOS (away) 108-99
            {
                "game_key": "2026-11-22_LAL_BOS",
                "game_date_et": "2026-11-22",
                "season": "2026-27",
                "team": "LAL",
                "opponent": "BOS",
                "is_home": True,
                "pts": 108,
                "opp_pts": 99,
                "q1_pts": 26,
                "bench_pts": 35,
                "bench_min": 80.0,
                "tov": 11,
                "pf": 19,
                "possessions_est": 95.0,
            },
            {
                "game_key": "2026-11-22_LAL_BOS",
                "game_date_et": "2026-11-22",
                "season": "2026-27",
                "team": "BOS",
                "opponent": "LAL",
                "is_home": False,
                "pts": 99,
                "opp_pts": 108,
                "q1_pts": 20,
                "bench_pts": 20,
                "bench_min": 75.0,
                "tov": 15,
                "pf": 21,
                "possessions_est": 96.0,
            },
        ]
    )

    pb = pd.DataFrame(
        [
            {"game_key": "2026-11-20_BOS_LAL", "team": "BOS", "pts": 32, "fg3m": 6, "is_double_double": True},
            {"game_key": "2026-11-20_BOS_LAL", "team": "LAL", "pts": 27, "fg3m": 2, "is_double_double": True},
            {"game_key": "2026-11-22_LAL_BOS", "team": "LAL", "pts": 28, "fg3m": 4, "is_double_double": True},
            {"game_key": "2026-11-22_LAL_BOS", "team": "BOS", "pts": 20, "fg3m": 3, "is_double_double": False},
        ]
    )

    games_df, summary_df = build_team_recent_tables(gm, tb, pb, n_games=1)
    # n_games=1 -> only the 2026-11-22 game for each team
    assert len(games_df) == 2
    assert set(games_df["game_date_et"]) == {"2026-11-22"}

    # Full 2-game check
    games2, sum2 = build_team_recent_tables(gm, tb, pb, n_games=10)
    lal_g1 = games2[(games2["team"] == "LAL") & (games2["game_key"] == "2026-11-20_BOS_LAL")].iloc[0]
    assert lal_g1["q1_team_win"] == 0
    assert lal_g1["q3_team_bench_more"] == 1  # LAL bench 40 > BOS bench 25
    assert lal_g1["q4_team_more_tov"] == 1    # LAL tov 14 > BOS tov 10
    assert lal_g1["q5_team_more_pf"] == 1     # LAL pf 22 > BOS pf 18
    assert lal_g1["q4_max_team_margin"] == 3  # flipped from home min -3
    assert lal_g1["q4_min_team_margin"] == -8 # flipped from home max +8

    lal_sum = sum2[sum2["team"] == "LAL"].iloc[0]
    assert lal_sum["games"] == 2
    assert lal_sum["wins"] == 1
    assert lal_sum["q3_bench_more_pct"] == 100.0
    assert lal_sum["avg_possessions"] == 97.0
    assert lal_sum["q10_team_25plus_pct"] == 100.0
    assert lal_sum["q10_opp_25plus_pct"] == 50.0
    assert lal_sum["close_game_pct"] == 50.0


def test_build_team_game_logs_rest_days_b2b_and_season_counts():
    gm = pd.DataFrame(
        [
            {
                "game_key": "2026-11-20_BOS_LAL",
                "season_type": "regular",
                "is_overtime": False,
                "dd_player_count": 2,
                "q4_max_home_margin": 5,
                "q4_min_home_margin": -2,
                "max_player_pts": 30,
                "max_player_fg3m": 5,
                "loser_max_player_pts": 26,
                "y_q2_two_plus_dd": 1,
                "y_q6_both_lead_q4": 1,
                "y_q7_both_q1_25plus": 1,
                "y_q8_any_30plus": 1,
                "y_q9_any_5plus_3pm": 1,
                "y_q10_loser_25plus": 1,
            },
            {
                "game_key": "2026-11-21_LAL_BOS",
                "season_type": "regular",
                "is_overtime": False,
                "dd_player_count": 1,
                "q4_max_home_margin": 10,
                "q4_min_home_margin": 1,
                "max_player_pts": 24,
                "max_player_fg3m": 4,
                "loser_max_player_pts": 20,
                "y_q2_two_plus_dd": 0,
                "y_q6_both_lead_q4": 0,
                "y_q7_both_q1_25plus": 0,
                "y_q8_any_30plus": 0,
                "y_q9_any_5plus_3pm": 0,
                "y_q10_loser_25plus": 0,
            },
        ]
    )
    tb = pd.DataFrame(
        [
            {
                "game_key": "2026-11-20_BOS_LAL",
                "game_date_et": "2026-11-20",
                "season": "2026-27",
                "team": "BOS",
                "opponent": "LAL",
                "is_home": True,
                "pts": 112,
                "opp_pts": 108,
                "q1_pts": 28,
                "bench_pts": 30,
                "bench_min": 80.0,
                "tov": 12,
                "pf": 20,
                "possessions_est": 98.0,
            },
            {
                "game_key": "2026-11-20_BOS_LAL",
                "game_date_et": "2026-11-20",
                "season": "2026-27",
                "team": "LAL",
                "opponent": "BOS",
                "is_home": False,
                "pts": 108,
                "opp_pts": 112,
                "q1_pts": 26,
                "bench_pts": 28,
                "bench_min": 78.0,
                "tov": 14,
                "pf": 19,
                "possessions_est": 98.0,
            },
            {
                "game_key": "2026-11-21_LAL_BOS",
                "game_date_et": "2026-11-21",
                "season": "2026-27",
                "team": "LAL",
                "opponent": "BOS",
                "is_home": True,
                "pts": 105,
                "opp_pts": 95,
                "q1_pts": 25,
                "bench_pts": 32,
                "bench_min": 82.0,
                "tov": 10,
                "pf": 18,
                "possessions_est": 96.0,
            },
            {
                "game_key": "2026-11-21_LAL_BOS",
                "game_date_et": "2026-11-21",
                "season": "2026-27",
                "team": "BOS",
                "opponent": "LAL",
                "is_home": False,
                "pts": 95,
                "opp_pts": 105,
                "q1_pts": 22,
                "bench_pts": 22,
                "bench_min": 75.0,
                "tov": 15,
                "pf": 21,
                "possessions_est": 96.0,
            },
        ]
    )
    pb = pd.DataFrame(
        [
            {"game_key": "2026-11-20_BOS_LAL", "team": "BOS", "pts": 30, "fg3m": 5, "is_double_double": True},
            {"game_key": "2026-11-20_BOS_LAL", "team": "LAL", "pts": 26, "fg3m": 2, "is_double_double": True},
            {"game_key": "2026-11-21_LAL_BOS", "team": "LAL", "pts": 24, "fg3m": 4, "is_double_double": True},
            {"game_key": "2026-11-21_LAL_BOS", "team": "BOS", "pts": 20, "fg3m": 3, "is_double_double": False},
        ]
    )

    logs = build_team_game_logs(gm, tb, pb)
    assert len(logs) == 4
    bos_g1 = logs[(logs["team"] == "BOS") & (logs["game_date_et"] == "2026-11-20")].iloc[0]
    bos_g2 = logs[(logs["team"] == "BOS") & (logs["game_date_et"] == "2026-11-21")].iloc[0]

    assert bos_g1["rest_days"] == MAX_REST_DAYS
    assert bos_g1["is_b2b"] == 0
    assert bos_g1["games_in_season"] == 0
    assert bos_g1["is_close_game"] == 1  # |112 - 108| = 4 <= 6
    assert bos_g1["q10_team_25plus"] == 1
    assert bos_g1["q10_opp_25plus"] == 1

    assert bos_g2["rest_days"] == 0
    assert bos_g2["is_b2b"] == 1
    assert bos_g2["games_in_season"] == 1
    assert bos_g2["is_close_game"] == 0  # |95 - 105| = 10 > 6
    assert bos_g2["q10_team_25plus"] == 0
    assert bos_g2["q10_opp_25plus"] == 0

    summary = summarize_team_window(logs)
    bos_sum = summary[summary["team"] == "BOS"].iloc[0]
    assert bos_sum["avg_opp_dd"] == 1.0
    assert bos_sum["avg_team_max_pts"] == 25.0
    assert bos_sum["std_pts_margin"] == 7.0  # margins [+4, -10] -> mean -3, std(ddof=0) = 7.0
