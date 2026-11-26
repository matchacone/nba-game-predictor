"""Unit tests for all 10 binary target labels and edge cases."""

import pandas as pd

from src.transform.labels import (
    build_games_master,
    compute_is_double_double,
    compute_q4_margins_from_series,
)


def test_q4_margins_includes_entry_score():
    # Home enters Q4 leading by +2, then away immediately takes lead and holds it
    max_m, min_m = compute_q4_margins_from_series(
        entering_home=80,
        entering_away=78,
        q4_home_scores=[80, 80, 82],
        q4_away_scores=[81, 84, 85],
    )
    assert max_m == 2
    assert min_m == -4
    # Both led in Q4!
    assert max_m > 0 and min_m < 0


def test_q4_margins_tied_is_not_leading():
    # Home enters Q4 tied (0), never leads (>0), away leads
    max_m, min_m = compute_q4_margins_from_series(
        entering_home=80,
        entering_away=80,
        q4_home_scores=[80, 82],
        q4_away_scores=[83, 85],
    )
    assert max_m == 0
    assert min_m == -3
    assert not (max_m > 0 and min_m < 0)


def test_all_10_binary_labels_and_tie_handling():
    games_meta = pd.DataFrame(
        [
            {
                "game_key": "2025-01-10_BOS_LAL",
                "nba_game_id": "0022400500",
                "season": "2024-25",
                "season_type": "regular",
                "game_date_et": "2025-01-10",
                "home_team": "BOS",
                "away_team": "LAL",
                "is_overtime": False,
            }
        ]
    )
    team_box = pd.DataFrame(
        [
            {
                "game_key": "2025-01-10_BOS_LAL",
                "team": "BOS",
                "is_home": True,
                "pts": 110,
                "q1_pts": 25,
                "bench_pts": 30,
                "tov": 12,  # tied with LAL -> y_q4_home_more_tov must be 0
                "pf": 21,
            },
            {
                "game_key": "2025-01-10_BOS_LAL",
                "team": "LAL",
                "is_home": False,
                "pts": 105,
                "q1_pts": 26,
                "bench_pts": 25,
                "tov": 12,
                "pf": 19,
            },
        ]
    )
    player_box = pd.DataFrame(
        [
            # BOS starter: 31 pts, 10 reb (DD #1), 5 3PM
            {
                "game_key": "2025-01-10_BOS_LAL",
                "is_home": True,
                "is_starter": True,
                "pts": 31,
                "reb": 10,
                "ast": 4,
                "stl": 1,
                "blk": 0,
                "fg3m": 5,
            },
            # LAL starter (losing team): 25 pts, 10 blk (DD #2 via BLK!), 2 3PM
            {
                "game_key": "2025-01-10_BOS_LAL",
                "is_home": False,
                "is_starter": True,
                "pts": 25,
                "reb": 8,
                "ast": 3,
                "stl": 0,
                "blk": 10,
                "fg3m": 2,
            },
        ]
    )
    player_box["is_double_double"] = compute_is_double_double(player_box)
    assert player_box["is_double_double"].tolist() == [True, True]

    q4_margins = pd.DataFrame(
        [
            {
                "game_key": "2025-01-10_BOS_LAL",
                "q4_max_home_margin": 5,
                "q4_min_home_margin": -2,
            }
        ]
    )

    gm = build_games_master(games_meta, team_box, player_box, q4_margins)
    row = gm.iloc[0]

    assert row["y_q1_home_win"] == 1
    assert row["y_q2_two_plus_dd"] == 1
    assert row["y_q3_home_bench_more"] == 1
    assert row["y_q4_home_more_tov"] == 0  # tie: 12 == 12 -> strictly greater is 0
    assert row["y_q5_home_more_pf"] == 1
    assert row["y_q6_both_lead_q4"] == 1
    assert row["y_q7_both_q1_25plus"] == 1
    assert row["y_q8_any_30plus"] == 1
    assert row["y_q9_any_5plus_3pm"] == 1
    assert row["y_q10_loser_25plus"] == 1
    assert row["loser_max_player_pts"] == 25


def test_parse_sdv_stringified_linescores():
    from src.transform.normalize import _parse_linescores

    raw_str = (
        "[{'value': 25.0, 'displayValue': '25', 'period': 1.0}\n"
        " {'value': 22.0, 'displayValue': '22', 'period': 2.0}\n"
        " {'value': 34.0, 'displayValue': '34', 'period': 3.0}\n"
        " {'value': 22.0, 'displayValue': '22', 'period': 4.0}]"
    )
    assert _parse_linescores(raw_str) == {1: 25, 2: 22, 3: 34, 4: 22}
