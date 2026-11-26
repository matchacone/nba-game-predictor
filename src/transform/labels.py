"""Exact ground-truth target label computation and games_master assembly.

Computes all raw diagnostic fields and the exact 10 binary target labels (0/1 int8)
from the Home team perspective for asymmetric questions:
  1. y_q1_home_win        : home_pts > away_pts
  2. y_q2_two_plus_dd     : dd_player_count >= 2
  3. y_q3_home_bench_more : home_bench_pts > away_bench_pts
  4. y_q4_home_more_tov   : home_tov > away_tov
  5. y_q5_home_more_pf    : home_pf > away_pf  (personal fouls PF only)
  6. y_q6_both_lead_q4    : q4_max_home_margin > 0 AND q4_min_home_margin < 0 (Q4 only, no OT)
  7. y_q7_both_q1_25plus  : home_q1_pts >= 25 AND away_q1_pts >= 25
  8. y_q8_any_30plus      : max_player_pts >= 30
  9. y_q9_any_5plus_3pm   : max_player_fg3m >= 5
 10. y_q10_loser_25plus   : loser_max_player_pts >= 25
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_is_double_double(player_box: pd.DataFrame) -> pd.Series:
    """Return boolean Series: True if player recorded >= 10 in at least 2 of {PTS, REB, AST, STL, BLK}."""
    cats = ["pts", "reb", "ast", "stl", "blk"]
    ge10_count = sum((player_box[c].fillna(0) >= 10).astype("int8") for c in cats)
    return (ge10_count >= 2).astype("bool")


def compute_q4_margins_from_series(
    entering_home: int,
    entering_away: int,
    q4_home_scores: list[int] | np.ndarray,
    q4_away_scores: list[int] | np.ndarray,
) -> tuple[int, int]:
    """Compute (q4_max_home_margin, q4_min_home_margin) from Q4 entry score + Q4 event scores.

    Strictly considers the score entering Q4 and after every play-by-play event
    during period 4 (must NOT include overtime periods).
    """
    entry_margin = int(entering_home) - int(entering_away)
    if len(q4_home_scores) == 0:
        return entry_margin, entry_margin
    margins = np.asarray(q4_home_scores, dtype=np.int32) - np.asarray(q4_away_scores, dtype=np.int32)
    max_m = max(entry_margin, int(margins.max()))
    min_m = min(entry_margin, int(margins.min()))
    return max_m, min_m


def build_games_master(
    games_meta: pd.DataFrame,
    team_box: pd.DataFrame,
    player_box: pd.DataFrame,
    q4_margins: pd.DataFrame,
    existing_odds: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble games_master with all raw diagnostic fields and exact 10 binary target labels.

    Parameters
    ----------
    games_meta : DataFrame
        1 row per game with: game_key, nba_game_id, season, season_type,
        game_date_et, home_team, away_team, is_overtime.
    team_box : DataFrame
        2 rows per game (is_home True/False) with pts, q1_pts, bench_pts, tov, pf.
    player_box : DataFrame
        Active player rows with game_key, is_home, pts, fg3m, is_double_double.
    q4_margins : DataFrame
        1 row per game with: game_key, q4_max_home_margin, q4_min_home_margin.
    existing_odds : Optional DataFrame
        Optional odds columns keyed by game_key to preserve across rebuilds/updates.
    """
    home_tb = team_box[team_box["is_home"]].set_index("game_key")
    away_tb = team_box[~team_box["is_home"]].set_index("game_key")

    gm = games_meta.drop_duplicates(subset=["game_key"]).copy()

    # Map home & away team box stats
    gm["home_pts"] = gm["game_key"].map(home_tb["pts"])
    gm["away_pts"] = gm["game_key"].map(away_tb["pts"])
    gm["home_q1_pts"] = gm["game_key"].map(home_tb["q1_pts"])
    gm["away_q1_pts"] = gm["game_key"].map(away_tb["q1_pts"])
    gm["home_bench_pts"] = gm["game_key"].map(home_tb["bench_pts"])
    gm["away_bench_pts"] = gm["game_key"].map(away_tb["bench_pts"])
    gm["home_tov"] = gm["game_key"].map(home_tb["tov"])
    gm["away_tov"] = gm["game_key"].map(away_tb["tov"])
    gm["home_pf"] = gm["game_key"].map(home_tb["pf"])
    gm["away_pf"] = gm["game_key"].map(away_tb["pf"])

    # Player-level aggregates per game
    if not player_box.empty:
        pb = player_box.copy()
        if "is_double_double" not in pb.columns:
            pb["is_double_double"] = compute_is_double_double(pb)

        p_agg = pb.groupby("game_key").agg(
            dd_player_count=("is_double_double", "sum"),
            max_player_pts=("pts", "max"),
            max_player_fg3m=("fg3m", "max"),
        )
        home_max_pts = pb[pb["is_home"]].groupby("game_key")["pts"].max()
        away_max_pts = pb[~pb["is_home"]].groupby("game_key")["pts"].max()
    else:
        p_agg = pd.DataFrame(columns=["dd_player_count", "max_player_pts", "max_player_fg3m"])
        home_max_pts = pd.Series(dtype="int16")
        away_max_pts = pd.Series(dtype="int16")

    gm["dd_player_count"] = gm["game_key"].map(p_agg["dd_player_count"]).fillna(0).astype("int16")
    gm["max_player_pts"] = gm["game_key"].map(p_agg["max_player_pts"]).fillna(0).astype("int16")
    gm["max_player_fg3m"] = gm["game_key"].map(p_agg["max_player_fg3m"]).fillna(0).astype("int16")

    # Loser's max player points:
    # If home won (home_pts > away_pts), loser is away team; otherwise loser is home team.
    home_won = gm["home_pts"] > gm["away_pts"]
    h_max = gm["game_key"].map(home_max_pts).fillna(0)
    a_max = gm["game_key"].map(away_max_pts).fillna(0)
    gm["loser_max_player_pts"] = np.where(home_won, a_max, h_max).astype("int16")

    # Q4 margins
    q4_idx = q4_margins.drop_duplicates(subset=["game_key"]).set_index("game_key")
    gm["q4_max_home_margin"] = gm["game_key"].map(q4_idx["q4_max_home_margin"])
    gm["q4_min_home_margin"] = gm["game_key"].map(q4_idx["q4_min_home_margin"])

    # Odds columns (default NaN, optionally merged from existing_odds)
    odds_cols = [
        "p_fair_home_open",
        "p_fair_home_close",
        "spread_home_close",
        "total_close",
    ]
    for col in odds_cols:
        if col not in gm.columns:
            gm[col] = np.nan

    if existing_odds is not None and not existing_odds.empty:
        eo = existing_odds.drop_duplicates(subset=["game_key"]).set_index("game_key")
        for col in odds_cols:
            if col in eo.columns:
                gm[col] = gm["game_key"].map(eo[col]).combine_first(gm[col])

    # Exact 10 binary target labels (0/1 int8, zero nulls)
    gm["y_q1_home_win"] = (gm["home_pts"] > gm["away_pts"]).astype("int8")
    gm["y_q2_two_plus_dd"] = (gm["dd_player_count"] >= 2).astype("int8")
    gm["y_q3_home_bench_more"] = (gm["home_bench_pts"] > gm["away_bench_pts"]).astype("int8")
    gm["y_q4_home_more_tov"] = (gm["home_tov"] > gm["away_tov"]).astype("int8")
    gm["y_q5_home_more_pf"] = (gm["home_pf"] > gm["away_pf"]).astype("int8")
    gm["y_q6_both_lead_q4"] = (
        (gm["q4_max_home_margin"] > 0) & (gm["q4_min_home_margin"] < 0)
    ).astype("int8")
    gm["y_q7_both_q1_25plus"] = (
        (gm["home_q1_pts"] >= 25) & (gm["away_q1_pts"] >= 25)
    ).astype("int8")
    gm["y_q8_any_30plus"] = (gm["max_player_pts"] >= 30).astype("int8")
    gm["y_q9_any_5plus_3pm"] = (gm["max_player_fg3m"] >= 5).astype("int8")
    gm["y_q10_loser_25plus"] = (gm["loser_max_player_pts"] >= 25).astype("int8")

    return gm
