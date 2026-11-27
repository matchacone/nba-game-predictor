"""Leak-free rolling last-N-games matchup feature builder for Q1–Q10 modeling.

Reuses `src.transform.team_recent.build_team_game_logs()` so that:
  - Historical training rows use strictly pre-game rolling last-N stats (`shift(1)`).
  - Upcoming matchups use each team's latest N completed games prior to `game_date_et`.
  - Both paths share the exact same feature names, definitions, and column ordering.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DEFAULT_RECENT_WINDOW,
    FEATURES_LAST10_PATH,
    GAMES_MASTER_PATH,
    PLAYER_BOX_PATH,
    PROCESSED_DIR,
    TARGET_LABEL_COLUMNS,
    TEAM_BOX_PATH,
)
from src.transform.team_recent import MAX_REST_DAYS, build_team_game_logs
from src.utils.teams import require_team_code
from src.utils.time_utils import make_game_key, season_str_from_date_et, to_game_date_et

logger = logging.getLogger(__name__)

# Mapping: output feature suffix -> source column in team_game_logs (rolled via mean)
TEAM_ROLLING_MEAN_SPECS: list[tuple[str, str]] = [
    ("avg_pts", "pts"),
    ("avg_opp_pts", "opp_pts"),
    ("avg_margin", "pts_margin"),
    ("avg_possessions", "possessions_est"),
    ("avg_q1_pts", "q1_pts"),
    ("avg_opp_q1_pts", "opp_q1_pts"),
    ("avg_bench_pts", "bench_pts"),
    ("avg_opp_bench_pts", "opp_bench_pts"),
    ("avg_bench_min", "bench_min"),
    ("avg_tov", "tov"),
    ("avg_opp_tov", "opp_tov"),
    ("avg_pf", "pf"),
    ("avg_opp_pf", "opp_pf"),
    ("avg_team_dd", "team_dd_count"),
    ("avg_opp_dd", "opp_dd_count"),
    ("avg_team_max_pts", "team_max_pts"),
    ("avg_opp_max_pts", "opp_max_pts"),
    ("avg_team_max_fg3m", "team_max_fg3m"),
    ("avg_opp_max_fg3m", "opp_max_fg3m"),
    # Binary Q1–Q10 & game-flow rates on [0.0, 1.0] scale
    ("win_rate", "q1_team_win"),
    ("close_game_rate", "is_close_game"),
    ("q2_2plus_dd_rate", "q2_game_two_plus_dd"),
    ("q3_bench_more_rate", "q3_team_bench_more"),
    ("q4_more_tov_rate", "q4_team_more_tov"),
    ("q5_more_pf_rate", "q5_team_more_pf"),
    ("q6_both_lead_q4_rate", "q6_game_both_lead_q4"),
    ("q7_both_q1_25_rate", "q7_game_both_q1_25plus"),
    ("q7_team_q1_25_rate", "q7_team_q1_25plus"),
    ("q7_opp_q1_25_rate", "q7_opp_q1_25plus"),
    ("q8_any_30plus_rate", "q8_game_any_30plus"),
    ("q8_team_30plus_rate", "q8_team_any_30plus"),
    ("q8_opp_30plus_rate", "q8_opp_any_30plus"),
    ("q9_any_5plus_3pm_rate", "q9_game_any_5plus_3pm"),
    ("q9_team_5plus_3pm_rate", "q9_team_any_5plus_3pm"),
    ("q9_opp_5plus_3pm_rate", "q9_opp_any_5plus_3pm"),
    ("q10_loser_25plus_rate", "q10_game_loser_25plus"),
    ("q10_team_25plus_rate", "q10_team_25plus"),
    ("q10_opp_25plus_rate", "q10_opp_25plus"),
]

TEAM_FEATURE_SUFFIXES: list[str] = (
    [name for name, _ in TEAM_ROLLING_MEAN_SPECS]
    + ["std_pts_margin", "rest_days", "is_b2b", "games_in_season"]
)

INTERACTION_FEATURE_COLUMNS: list[str] = [
    # Schedule & pace
    "is_playoffs",
    "is_playin",
    "rest_diff",
    "b2b_diff",
    "sum_possessions",
    "avg_possessions",
    # Q1: Home Win
    "diff_win_rate",
    "diff_avg_margin",
    "diff_avg_pts",
    "diff_avg_opp_pts",
    "h_exp_pts",
    "a_exp_pts",
    "exp_pts_diff",
    "exp_total_pts",
    # Q2: 2+ Double-Doubles
    "sum_avg_team_dd",
    "sum_avg_opp_dd",
    "exp_total_dd",
    "avg_q2_2plus_dd_rate",
    # Q3: Home Bench > Away Bench
    "diff_bench_pts",
    "diff_bench_matchup",
    "diff_bench_min",
    "diff_q3_bench_more_rate",
    # Q4: Home TOV > Away TOV
    "diff_tov",
    "diff_tov_matchup",
    "diff_q4_more_tov_rate",
    # Q5: Home PF > Away PF
    "diff_pf",
    "diff_pf_matchup",
    "diff_q5_more_pf_rate",
    # Q6: Both Lead in Q4
    "abs_diff_margin",
    "abs_diff_win_rate",
    "abs_exp_pts_diff",
    "avg_q6_both_lead_q4_rate",
    "avg_close_game_rate",
    "avg_std_pts_margin",
    # Q7: Both Q1 >= 25
    "h_exp_q1_pts",
    "a_exp_q1_pts",
    "min_exp_q1_pts",
    "sum_exp_q1_pts",
    "prod_q1_25_rate",
    "avg_q7_both_q1_25_rate",
    # Q8: Any 30+ Pt Player
    "max_avg_team_max_pts",
    "sum_avg_team_max_pts",
    "sum_avg_opp_max_pts",
    "indep_p_any_30plus",
    "avg_q8_any_30plus_rate",
    "sum_q8_opp_30plus_rate",
    # Q9: Any 5+ 3PM Player
    "max_avg_team_max_fg3m",
    "sum_avg_team_max_fg3m",
    "sum_avg_opp_max_fg3m",
    "indep_p_any_5plus_3pm",
    "avg_q9_any_5plus_3pm_rate",
    "sum_q9_opp_5plus_3pm_rate",
    # Q10: Loser 25+ Pt Player
    "min_avg_team_max_pts",
    "avg_q10_team_25plus_rate",
    "avg_q10_loser_25plus_rate",
    "underdog_25plus_rate",
    "underdog_avg_max_pts",
]

METADATA_STRING_COLUMNS: list[str] = [
    "game_key",
    "nba_game_id",
    "season",
    "season_type",
    "game_date_et",
    "home_team",
    "away_team",
]

METADATA_COLUMNS: list[str] = METADATA_STRING_COLUMNS + [
    "h_games_in_window",
    "a_games_in_window",
    "has_full_window",
]

FEATURE_COLUMNS: list[str] = (
    [f"h_{s}" for s in TEAM_FEATURE_SUFFIXES]
    + [f"a_{s}" for s in TEAM_FEATURE_SUFFIXES]
    + INTERACTION_FEATURE_COLUMNS
)


def _compute_rolling_team_features(
    team_logs: pd.DataFrame,
    window: int = DEFAULT_RECENT_WINDOW,
) -> pd.DataFrame:
    """Compute strictly pre-game (`shift(1)`) rolling last-N stats per `(team, game_key)`."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    logs = team_logs.sort_values(["team", "game_date_et", "game_key"], kind="mergesort").reset_index(
        drop=True
    )

    out = pd.DataFrame(
        {
            "game_key": logs["game_key"],
            "team": logs["team"],
            "is_home": logs["is_home"].astype("bool"),
            "rest_days": logs["rest_days"].astype("float64"),
            "is_b2b": logs["is_b2b"].astype("float64"),
            "games_in_season": logs["games_in_season"].astype("float64"),
        }
    )

    # Number of strictly prior games available in the window (0..window)
    prior_count = logs.groupby("team", sort=False).cumcount().clip(upper=window)
    out["games_in_window"] = prior_count.astype("int16")

    # Compute strictly shifted rolling means & margin std per team
    grp = logs.groupby("team", sort=False)
    for feat_name, src_col in TEAM_ROLLING_MEAN_SPECS:
        shifted = grp[src_col].shift(1).astype("float64")
        out[feat_name] = (
            shifted.groupby(logs["team"], sort=False)
            .rolling(window=window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )

    shifted_margin = grp["pts_margin"].shift(1).astype("float64")
    out["std_pts_margin"] = (
        shifted_margin.groupby(logs["team"], sort=False)
        .rolling(window=window, min_periods=1)
        .std(ddof=0)
        .reset_index(level=0, drop=True)
    )
    return out


def _add_matchup_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Attach matchup-level differential, sum, and analytical interaction features."""
    out = df.copy()

    season_type_s = out["season_type"].astype(str).str.lower()
    out["is_playoffs"] = (season_type_s == "playoffs").astype("int8")
    out["is_playin"] = (season_type_s == "playin").astype("int8")
    out["rest_diff"] = out["h_rest_days"] - out["a_rest_days"]
    out["b2b_diff"] = out["h_is_b2b"] - out["a_is_b2b"]
    out["sum_possessions"] = out["h_avg_possessions"] + out["a_avg_possessions"]
    out["avg_possessions"] = 0.5 * out["sum_possessions"]

    # Q1: Home Win
    out["diff_win_rate"] = out["h_win_rate"] - out["a_win_rate"]
    out["diff_avg_margin"] = out["h_avg_margin"] - out["a_avg_margin"]
    out["diff_avg_pts"] = out["h_avg_pts"] - out["a_avg_pts"]
    out["diff_avg_opp_pts"] = out["h_avg_opp_pts"] - out["a_avg_opp_pts"]
    out["h_exp_pts"] = 0.5 * (out["h_avg_pts"] + out["a_avg_opp_pts"])
    out["a_exp_pts"] = 0.5 * (out["a_avg_pts"] + out["h_avg_opp_pts"])
    out["exp_pts_diff"] = out["h_exp_pts"] - out["a_exp_pts"]
    out["exp_total_pts"] = out["h_exp_pts"] + out["a_exp_pts"]

    # Q2: 2+ Double-Doubles
    out["sum_avg_team_dd"] = out["h_avg_team_dd"] + out["a_avg_team_dd"]
    out["sum_avg_opp_dd"] = out["h_avg_opp_dd"] + out["a_avg_opp_dd"]
    out["exp_total_dd"] = 0.5 * (out["sum_avg_team_dd"] + out["sum_avg_opp_dd"])
    out["avg_q2_2plus_dd_rate"] = 0.5 * (out["h_q2_2plus_dd_rate"] + out["a_q2_2plus_dd_rate"])

    # Q3: Home Bench > Away Bench
    out["diff_bench_pts"] = out["h_avg_bench_pts"] - out["a_avg_bench_pts"]
    out["diff_bench_matchup"] = (out["h_avg_bench_pts"] + out["a_avg_opp_bench_pts"]) - (
        out["a_avg_bench_pts"] + out["h_avg_opp_bench_pts"]
    )
    out["diff_bench_min"] = out["h_avg_bench_min"] - out["a_avg_bench_min"]
    out["diff_q3_bench_more_rate"] = out["h_q3_bench_more_rate"] - out["a_q3_bench_more_rate"]

    # Q4: Home TOV > Away TOV
    out["diff_tov"] = out["h_avg_tov"] - out["a_avg_tov"]
    out["diff_tov_matchup"] = (out["h_avg_tov"] + out["a_avg_opp_tov"]) - (
        out["a_avg_tov"] + out["h_avg_opp_tov"]
    )
    out["diff_q4_more_tov_rate"] = out["h_q4_more_tov_rate"] - out["a_q4_more_tov_rate"]

    # Q5: Home PF > Away PF
    out["diff_pf"] = out["h_avg_pf"] - out["a_avg_pf"]
    out["diff_pf_matchup"] = (out["h_avg_pf"] + out["a_avg_opp_pf"]) - (
        out["a_avg_pf"] + out["h_avg_opp_pf"]
    )
    out["diff_q5_more_pf_rate"] = out["h_q5_more_pf_rate"] - out["a_q5_more_pf_rate"]

    # Q6: Both Lead in Q4
    out["abs_diff_margin"] = out["diff_avg_margin"].abs()
    out["abs_diff_win_rate"] = out["diff_win_rate"].abs()
    out["abs_exp_pts_diff"] = out["exp_pts_diff"].abs()
    out["avg_q6_both_lead_q4_rate"] = 0.5 * (
        out["h_q6_both_lead_q4_rate"] + out["a_q6_both_lead_q4_rate"]
    )
    out["avg_close_game_rate"] = 0.5 * (out["h_close_game_rate"] + out["a_close_game_rate"])
    out["avg_std_pts_margin"] = 0.5 * (out["h_std_pts_margin"] + out["a_std_pts_margin"])

    # Q7: Both Q1 >= 25
    out["h_exp_q1_pts"] = 0.5 * (out["h_avg_q1_pts"] + out["a_avg_opp_q1_pts"])
    out["a_exp_q1_pts"] = 0.5 * (out["a_avg_q1_pts"] + out["h_avg_opp_q1_pts"])
    out["min_exp_q1_pts"] = np.minimum(out["h_exp_q1_pts"], out["a_exp_q1_pts"])
    out["sum_exp_q1_pts"] = out["h_exp_q1_pts"] + out["a_exp_q1_pts"]
    out["prod_q1_25_rate"] = out["h_q7_team_q1_25_rate"] * out["a_q7_team_q1_25_rate"]
    out["avg_q7_both_q1_25_rate"] = 0.5 * (
        out["h_q7_both_q1_25_rate"] + out["a_q7_both_q1_25_rate"]
    )

    # Q8: Any 30+ Pt Player
    out["max_avg_team_max_pts"] = np.maximum(out["h_avg_team_max_pts"], out["a_avg_team_max_pts"])
    out["sum_avg_team_max_pts"] = out["h_avg_team_max_pts"] + out["a_avg_team_max_pts"]
    out["sum_avg_opp_max_pts"] = out["h_avg_opp_max_pts"] + out["a_avg_opp_max_pts"]
    out["indep_p_any_30plus"] = 1.0 - (1.0 - out["h_q8_team_30plus_rate"]) * (
        1.0 - out["a_q8_team_30plus_rate"]
    )
    out["avg_q8_any_30plus_rate"] = 0.5 * (
        out["h_q8_any_30plus_rate"] + out["a_q8_any_30plus_rate"]
    )
    out["sum_q8_opp_30plus_rate"] = out["h_q8_opp_30plus_rate"] + out["a_q8_opp_30plus_rate"]

    # Q9: Any 5+ 3PM Player
    out["max_avg_team_max_fg3m"] = np.maximum(
        out["h_avg_team_max_fg3m"], out["a_avg_team_max_fg3m"]
    )
    out["sum_avg_team_max_fg3m"] = out["h_avg_team_max_fg3m"] + out["a_avg_team_max_fg3m"]
    out["sum_avg_opp_max_fg3m"] = out["h_avg_opp_max_fg3m"] + out["a_avg_opp_max_fg3m"]
    out["indep_p_any_5plus_3pm"] = 1.0 - (1.0 - out["h_q9_team_5plus_3pm_rate"]) * (
        1.0 - out["a_q9_team_5plus_3pm_rate"]
    )
    out["avg_q9_any_5plus_3pm_rate"] = 0.5 * (
        out["h_q9_any_5plus_3pm_rate"] + out["a_q9_any_5plus_3pm_rate"]
    )
    out["sum_q9_opp_5plus_3pm_rate"] = (
        out["h_q9_opp_5plus_3pm_rate"] + out["a_q9_opp_5plus_3pm_rate"]
    )

    # Q10: Loser 25+ Pt Player
    out["min_avg_team_max_pts"] = np.minimum(out["h_avg_team_max_pts"], out["a_avg_team_max_pts"])
    out["avg_q10_team_25plus_rate"] = 0.5 * (
        out["h_q10_team_25plus_rate"] + out["a_q10_team_25plus_rate"]
    )
    out["avg_q10_loser_25plus_rate"] = 0.5 * (
        out["h_q10_loser_25plus_rate"] + out["a_q10_loser_25plus_rate"]
    )
    home_fav = out["h_avg_margin"] >= out["a_avg_margin"]
    out["underdog_25plus_rate"] = np.where(
        home_fav, out["a_q10_team_25plus_rate"], out["h_q10_team_25plus_rate"]
    )
    out["underdog_avg_max_pts"] = np.where(
        home_fav, out["a_avg_team_max_pts"], out["h_avg_team_max_pts"]
    )

    return out


def build_historical_last10_features(
    games_master: pd.DataFrame,
    team_box: pd.DataFrame,
    player_box: pd.DataFrame,
    *,
    window: int = DEFAULT_RECENT_WINDOW,
) -> pd.DataFrame:
    """Build the full historical pre-game rolling last-N feature matrix with Q1–Q10 targets.

    Returns 1 row per `game_key` sorted chronologically, with columns:
      METADATA_COLUMNS + FEATURE_COLUMNS + optional odds columns + TARGET_LABEL_COLUMNS.
    """
    team_logs = build_team_game_logs(games_master, team_box, player_box)
    rolled = _compute_rolling_team_features(team_logs, window=window)

    keep_cols = ["game_key", "games_in_window"] + TEAM_FEATURE_SUFFIXES
    home_feats = rolled[rolled["is_home"]][keep_cols].rename(
        columns={c: f"h_{c}" for c in keep_cols if c != "game_key"}
    )
    away_feats = rolled[~rolled["is_home"]][keep_cols].rename(
        columns={c: f"a_{c}" for c in keep_cols if c != "game_key"}
    )

    base_meta_cols = [
        "game_key",
        "nba_game_id",
        "season",
        "season_type",
        "game_date_et",
        "home_team",
        "away_team",
    ]
    optional_odds_cols = [
        c
        for c in ("p_fair_home_open", "p_fair_home_close", "spread_home_close", "total_close")
        if c in games_master.columns
    ]
    target_cols = [c for c in TARGET_LABEL_COLUMNS if c in games_master.columns]

    gm_cols = [c for c in base_meta_cols if c in games_master.columns] + optional_odds_cols + target_cols
    df = games_master[gm_cols].copy()
    if "nba_game_id" not in df.columns:
        df["nba_game_id"] = pd.NA

    df = df.merge(home_feats, on="game_key", how="left")
    df = df.merge(away_feats, on="game_key", how="left")

    df["h_games_in_window"] = df["h_games_in_window"].fillna(0).astype("int16")
    df["a_games_in_window"] = df["a_games_in_window"].fillna(0).astype("int16")
    df["has_full_window"] = (
        (df["h_games_in_window"] >= window) & (df["a_games_in_window"] >= window)
    ).astype("bool")

    df = _add_matchup_interactions(df)
    for col in METADATA_STRING_COLUMNS:
        df[col] = df[col].astype("string")

    final_cols = METADATA_COLUMNS + FEATURE_COLUMNS + optional_odds_cols + target_cols
    return (
        df[final_cols]
        .sort_values(["game_date_et", "game_key"], kind="mergesort")
        .reset_index(drop=True)
    )


def _snapshot_team_prior_window(
    team_logs: pd.DataFrame,
    team: str,
    game_date_et: str,
    season: str,
    window: int,
) -> dict[str, float | int]:
    """Compute a single team's strictly pre-game last-N snapshot before `game_date_et`."""
    prior = team_logs[(team_logs["team"] == team) & (team_logs["game_date_et"] < game_date_et)]
    prior = prior.sort_values(["game_date_et", "game_key"], kind="mergesort")

    # Pre-game schedule context relative to game_date_et
    if prior.empty:
        rest_days = float(MAX_REST_DAYS)
        games_in_season = 0.0
    else:
        last_date = pd.Timestamp(prior["game_date_et"].iloc[-1])
        cur_date = pd.Timestamp(game_date_et)
        raw_rest = int((cur_date - last_date).days) - 1
        rest_days = float(min(max(raw_rest, 0), MAX_REST_DAYS))
        games_in_season = float((prior["season"] == season).sum())

    is_b2b = 1.0 if rest_days == 0.0 else 0.0
    tail = prior.tail(window)
    n_avail = len(tail)

    snap: dict[str, float | int] = {
        "games_in_window": int(n_avail),
        "rest_days": rest_days,
        "is_b2b": is_b2b,
        "games_in_season": games_in_season,
    }
    if n_avail == 0:
        for feat_name, _ in TEAM_ROLLING_MEAN_SPECS:
            snap[feat_name] = float("nan")
        snap["std_pts_margin"] = float("nan")
    else:
        for feat_name, src_col in TEAM_ROLLING_MEAN_SPECS:
            snap[feat_name] = float(tail[src_col].astype("float64").mean())
        snap["std_pts_margin"] = float(tail["pts_margin"].astype("float64").std(ddof=0))
    return snap


def build_matchup_last10_features(
    matchups: pd.DataFrame,
    team_logs: pd.DataFrame,
    *,
    window: int = DEFAULT_RECENT_WINDOW,
) -> pd.DataFrame:
    """Build identical last-N feature rows for upcoming (or arbitrary) matchups.

    `matchups` must contain columns: `game_date_et`, `home_team`, `away_team`
    (optional: `game_key`, `season`, `season_type`, `nba_game_id`).
    Only completed games in `team_logs` strictly before each matchup's `game_date_et`
    are used, guaranteeing exact train/serve feature parity with
    `build_historical_last10_features()`.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")

    logs_sorted = team_logs.sort_values(
        ["team", "game_date_et", "game_key"], kind="mergesort"
    ).reset_index(drop=True)

    rows: list[dict[str, object]] = []
    for _, m in matchups.iterrows():
        gdate = to_game_date_et(str(m["game_date_et"]))
        home = require_team_code(m["home_team"])
        away = require_team_code(m["away_team"])
        gkey = str(m["game_key"]) if "game_key" in matchups.columns and pd.notna(m["game_key"]) else make_game_key(gdate, home, away)
        season = str(m["season"]) if "season" in matchups.columns and pd.notna(m["season"]) else season_str_from_date_et(gdate)
        season_type = str(m["season_type"]) if "season_type" in matchups.columns and pd.notna(m["season_type"]) else "regular"
        nba_gid = m["nba_game_id"] if "nba_game_id" in matchups.columns else pd.NA

        h_snap = _snapshot_team_prior_window(logs_sorted, home, gdate, season, window)
        a_snap = _snapshot_team_prior_window(logs_sorted, away, gdate, season, window)

        row: dict[str, object] = {
            "game_key": gkey,
            "nba_game_id": nba_gid,
            "season": season,
            "season_type": season_type,
            "game_date_et": gdate,
            "home_team": home,
            "away_team": away,
            "h_games_in_window": int(h_snap["games_in_window"]),
            "a_games_in_window": int(a_snap["games_in_window"]),
            "has_full_window": bool(
                h_snap["games_in_window"] >= window and a_snap["games_in_window"] >= window
            ),
        }
        for s in TEAM_FEATURE_SUFFIXES:
            row[f"h_{s}"] = h_snap[s]
            row[f"a_{s}"] = a_snap[s]
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=METADATA_COLUMNS + FEATURE_COLUMNS)

    df = pd.DataFrame(rows)
    df["h_games_in_window"] = df["h_games_in_window"].astype("int16")
    df["a_games_in_window"] = df["a_games_in_window"].astype("int16")
    df["has_full_window"] = df["has_full_window"].astype("bool")

    df = _add_matchup_interactions(df)
    for col in METADATA_STRING_COLUMNS:
        df[col] = df[col].astype("string")
    return df[METADATA_COLUMNS + FEATURE_COLUMNS].reset_index(drop=True)


def export_last10_features(
    *,
    window: int = DEFAULT_RECENT_WINDOW,
    output_path: Path | None = None,
    master_path: Path = GAMES_MASTER_PATH,
    team_box_path: Path = TEAM_BOX_PATH,
    player_box_path: Path = PLAYER_BOX_PATH,
) -> tuple[pd.DataFrame, Path]:
    """Load processed core tables, build rolling last-N feature Parquet, and write atomically."""
    for p in (master_path, team_box_path, player_box_path):
        if not p.exists():
            raise FileNotFoundError(f"Required processed table missing: {p}")

    gm = pd.read_parquet(master_path)
    tb = pd.read_parquet(team_box_path)
    pb = pd.read_parquet(player_box_path)

    features_df = build_historical_last10_features(gm, tb, pb, window=window)

    if output_path is None:
        dest = (
            FEATURES_LAST10_PATH
            if window == DEFAULT_RECENT_WINDOW
            else PROCESSED_DIR / f"features_last{window}.parquet"
        )
    else:
        dest = Path(output_path)

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.tmp")
    features_df.to_parquet(tmp, index=False, engine="pyarrow")
    tmp.replace(dest)

    full_rows = int(features_df["has_full_window"].sum())
    logger.info(
        "Wrote %s (%d total rows, %d with full %d-game window, %d feature columns)",
        dest,
        len(features_df),
        full_rows,
        window,
        len(FEATURE_COLUMNS),
    )
    return features_df, dest
