"""Team-centric chronological Q1–Q10 game logs and last-N games extraction.

Provides reusable building blocks shared by both `cli.py team-recent` and the
rolling last-N feature pipeline (`src/features/last10.py`):
  1. `build_team_game_logs`   : Full chronological team-perspective log (2 rows per game,
                                asymmetric Q1/Q3/Q4/Q5 & Q4 margins oriented to `team`).
  2. `summarize_team_window`  : 1-row-per-team summary over any windowed game log.
  3. `build_team_recent_tables` / `export_team_recent` : Last-N games per team & 30-team
                                summary export (Parquet + CSV).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    DEFAULT_RECENT_WINDOW,
    GAMES_MASTER_PATH,
    PLAYER_BOX_PATH,
    PROCESSED_DIR,
    TEAM_BOX_PATH,
)
from src.utils.teams import normalize_team_code

logger = logging.getLogger(__name__)

# Cap rest_days at 7 so offseason / All-Star breaks represent "fully rested" cleanly.
MAX_REST_DAYS = 7


def build_team_game_logs(
    games_master: pd.DataFrame,
    team_box: pd.DataFrame,
    player_box: pd.DataFrame,
    *,
    season: str | None = None,
    teams: list[str] | None = None,
) -> pd.DataFrame:
    """Build the full chronological team-perspective game log for Q1–Q10 analysis.

    Asymmetric questions (Q1 win, Q3 bench, Q4 turnovers, Q5 personal fouls) and
    Q4 margins are oriented from `team`'s own perspective. Symmetric game-level
    questions (Q2, Q6, Q7, Q8, Q9, Q10) are preserved alongside team/opponent
    breakdowns (`team_q1_25plus`, `team_any_30plus`, `team_25plus`, etc.) and
    pre-game schedule context (`rest_days`, `is_b2b`, `games_in_season`).
    """
    tb = team_box.copy()
    tb = tb.sort_values(["team", "game_date_et", "game_key"], kind="mergesort").reset_index(drop=True)

    # Pre-game schedule context computed on the full chronological team history
    # before any season/team subsetting so openers have exact rest & season counts.
    dates = pd.to_datetime(tb["game_date_et"])
    prev_dates = dates.groupby(tb["team"]).shift(1)
    # 0 rest days = back-to-back (played yesterday); cap at MAX_REST_DAYS
    raw_rest = (dates - prev_dates).dt.days - 1
    tb["rest_days"] = raw_rest.clip(lower=0, upper=MAX_REST_DAYS).fillna(MAX_REST_DAYS).astype("int16")
    tb["is_b2b"] = (tb["rest_days"] == 0).astype("int8")
    tb["games_in_season"] = tb.groupby(["team", "season"]).cumcount().astype("int16")

    if season:
        tb = tb[tb["season"] == season].copy()
    if teams:
        norm_teams = {normalize_team_code(t) for t in teams}
        norm_teams.discard(None)
        tb = tb[tb["team"].isin(norm_teams)].copy()

    # Join opponent's team_box row for the same game (from unfiltered team_box)
    opp_cols = ["game_key", "team", "q1_pts", "bench_pts", "tov", "pf", "possessions_est"]
    opp_tb = team_box[opp_cols].rename(
        columns={
            "team": "opponent",
            "q1_pts": "opp_q1_pts",
            "bench_pts": "opp_bench_pts",
            "tov": "opp_tov",
            "pf": "opp_pf",
            "possessions_est": "opp_possessions_est",
        }
    )
    df = tb.merge(opp_tb, on=["game_key", "opponent"], how="left")

    # Join game-level metadata & symmetric labels from games_master
    gm_cols = [
        "game_key",
        "season_type",
        "is_overtime",
        "dd_player_count",
        "q4_max_home_margin",
        "q4_min_home_margin",
        "max_player_pts",
        "max_player_fg3m",
        "loser_max_player_pts",
        "y_q2_two_plus_dd",
        "y_q6_both_lead_q4",
        "y_q7_both_q1_25plus",
        "y_q8_any_30plus",
        "y_q9_any_5plus_3pm",
        "y_q10_loser_25plus",
        "p_fair_home_open",
        "p_fair_home_close",
        "spread_home_close",
        "total_close",
    ]
    available_gm_cols = [c for c in gm_cols if c in games_master.columns]
    df = df.merge(games_master[available_gm_cols], on="game_key", how="left")

    # Compute team-level player highs & DD counts from player_box
    relevant_keys = set(df["game_key"].unique())
    pb_sub = player_box[player_box["game_key"].isin(relevant_keys)]
    if not pb_sub.empty:
        p_team_agg = (
            pb_sub.groupby(["game_key", "team"], as_index=False)
            .agg(
                team_dd_count=("is_double_double", "sum"),
                team_max_pts=("pts", "max"),
                team_max_fg3m=("fg3m", "max"),
            )
        )
    else:
        p_team_agg = pd.DataFrame(
            columns=["game_key", "team", "team_dd_count", "team_max_pts", "team_max_fg3m"]
        )

    p_opp_agg = p_team_agg.rename(
        columns={
            "team": "opponent",
            "team_dd_count": "opp_dd_count",
            "team_max_pts": "opp_max_pts",
            "team_max_fg3m": "opp_max_fg3m",
        }
    )
    df = df.merge(p_team_agg, on=["game_key", "team"], how="left")
    df = df.merge(p_opp_agg, on=["game_key", "opponent"], how="left")

    for col in (
        "team_dd_count",
        "team_max_pts",
        "team_max_fg3m",
        "opp_dd_count",
        "opp_max_pts",
        "opp_max_fg3m",
    ):
        df[col] = df[col].fillna(0).astype("int16")

    # Orient margins & asymmetric Q1/Q3/Q4/Q5 flags from `team`'s perspective
    df["pts_margin"] = (df["pts"] - df["opp_pts"]).astype("int16")
    df["is_close_game"] = (df["pts_margin"].abs() <= 6).astype("int8")
    df["q4_max_team_margin"] = np.where(
        df["is_home"], df["q4_max_home_margin"], -df["q4_min_home_margin"]
    ).astype("int16")
    df["q4_min_team_margin"] = np.where(
        df["is_home"], df["q4_min_home_margin"], -df["q4_max_home_margin"]
    ).astype("int16")

    # Team-perspective binary indicators for Q1–Q10
    df["q1_team_win"] = (df["pts"] > df["opp_pts"]).astype("int8")
    df["q2_game_two_plus_dd"] = df["y_q2_two_plus_dd"].astype("int8")
    df["q3_team_bench_more"] = (df["bench_pts"] > df["opp_bench_pts"]).astype("int8")
    df["q4_team_more_tov"] = (df["tov"] > df["opp_tov"]).astype("int8")
    df["q5_team_more_pf"] = (df["pf"] > df["opp_pf"]).astype("int8")
    df["q6_game_both_lead_q4"] = df["y_q6_both_lead_q4"].astype("int8")
    df["q7_game_both_q1_25plus"] = df["y_q7_both_q1_25plus"].astype("int8")
    df["q7_team_q1_25plus"] = (df["q1_pts"] >= 25).astype("int8")
    df["q7_opp_q1_25plus"] = (df["opp_q1_pts"] >= 25).astype("int8")
    df["q8_game_any_30plus"] = df["y_q8_any_30plus"].astype("int8")
    df["q8_team_any_30plus"] = (df["team_max_pts"] >= 30).astype("int8")
    df["q8_opp_any_30plus"] = (df["opp_max_pts"] >= 30).astype("int8")
    df["q9_game_any_5plus_3pm"] = df["y_q9_any_5plus_3pm"].astype("int8")
    df["q9_team_any_5plus_3pm"] = (df["team_max_fg3m"] >= 5).astype("int8")
    df["q9_opp_any_5plus_3pm"] = (df["opp_max_fg3m"] >= 5).astype("int8")
    df["q10_game_loser_25plus"] = df["y_q10_loser_25plus"].astype("int8")
    df["q10_team_25plus"] = (df["team_max_pts"] >= 25).astype("int8")
    df["q10_opp_25plus"] = (df["opp_max_pts"] >= 25).astype("int8")

    ordered_cols = [
        "team",
        "game_date_et",
        "game_key",
        "season",
        "season_type",
        "opponent",
        "is_home",
        "is_overtime",
        "rest_days",
        "is_b2b",
        "games_in_season",
        # Scores & raw stats
        "pts",
        "opp_pts",
        "pts_margin",
        "is_close_game",
        "q1_pts",
        "opp_q1_pts",
        "bench_pts",
        "opp_bench_pts",
        "bench_min",
        "tov",
        "opp_tov",
        "pf",
        "opp_pf",
        "possessions_est",
        "dd_player_count",
        "team_dd_count",
        "opp_dd_count",
        "q4_max_team_margin",
        "q4_min_team_margin",
        "team_max_pts",
        "opp_max_pts",
        "team_max_fg3m",
        "opp_max_fg3m",
        "loser_max_player_pts",
        # Q1–Q10 binary indicators
        "q1_team_win",
        "q2_game_two_plus_dd",
        "q3_team_bench_more",
        "q4_team_more_tov",
        "q5_team_more_pf",
        "q6_game_both_lead_q4",
        "q7_game_both_q1_25plus",
        "q7_team_q1_25plus",
        "q7_opp_q1_25plus",
        "q8_game_any_30plus",
        "q8_team_any_30plus",
        "q8_opp_any_30plus",
        "q9_game_any_5plus_3pm",
        "q9_team_any_5plus_3pm",
        "q9_opp_any_5plus_3pm",
        "q10_game_loser_25plus",
        "q10_team_25plus",
        "q10_opp_25plus",
    ]
    return (
        df[ordered_cols]
        .sort_values(["team", "game_date_et", "game_key"], kind="mergesort")
        .reset_index(drop=True)
    )


def summarize_team_window(team_games: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a windowed team-perspective game log into a 1-row-per-team summary."""
    summary = (
        team_games.groupby("team", as_index=False)
        .agg(
            games=("game_key", "count"),
            first_date_et=("game_date_et", "min"),
            last_date_et=("game_date_et", "max"),
            wins=("q1_team_win", "sum"),
            q1_win_pct=("q1_team_win", lambda s: round(100.0 * s.mean(), 1)),
            avg_pts=("pts", lambda s: round(float(s.mean()), 1)),
            avg_opp_pts=("opp_pts", lambda s: round(float(s.mean()), 1)),
            avg_margin=("pts_margin", lambda s: round(float(s.mean()), 1)),
            std_pts_margin=("pts_margin", lambda s: round(float(s.std(ddof=0)), 2)),
            close_game_pct=("is_close_game", lambda s: round(100.0 * s.mean(), 1)),
            avg_possessions=("possessions_est", lambda s: round(float(s.mean()), 1)),
            q2_2plus_dd_pct=("q2_game_two_plus_dd", lambda s: round(100.0 * s.mean(), 1)),
            avg_team_dd=("team_dd_count", lambda s: round(float(s.mean()), 2)),
            avg_opp_dd=("opp_dd_count", lambda s: round(float(s.mean()), 2)),
            q3_bench_more_pct=("q3_team_bench_more", lambda s: round(100.0 * s.mean(), 1)),
            avg_bench_pts=("bench_pts", lambda s: round(float(s.mean()), 1)),
            avg_opp_bench_pts=("opp_bench_pts", lambda s: round(float(s.mean()), 1)),
            avg_bench_min=("bench_min", lambda s: round(float(s.mean()), 1)),
            q4_more_tov_pct=("q4_team_more_tov", lambda s: round(100.0 * s.mean(), 1)),
            avg_tov=("tov", lambda s: round(float(s.mean()), 1)),
            avg_opp_tov=("opp_tov", lambda s: round(float(s.mean()), 1)),
            q5_more_pf_pct=("q5_team_more_pf", lambda s: round(100.0 * s.mean(), 1)),
            avg_pf=("pf", lambda s: round(float(s.mean()), 1)),
            avg_opp_pf=("opp_pf", lambda s: round(float(s.mean()), 1)),
            q6_both_lead_q4_pct=("q6_game_both_lead_q4", lambda s: round(100.0 * s.mean(), 1)),
            q7_both_q1_25_pct=("q7_game_both_q1_25plus", lambda s: round(100.0 * s.mean(), 1)),
            q7_team_q1_25_pct=("q7_team_q1_25plus", lambda s: round(100.0 * s.mean(), 1)),
            q7_opp_q1_25_pct=("q7_opp_q1_25plus", lambda s: round(100.0 * s.mean(), 1)),
            avg_q1_pts=("q1_pts", lambda s: round(float(s.mean()), 1)),
            avg_opp_q1_pts=("opp_q1_pts", lambda s: round(float(s.mean()), 1)),
            q8_any_30plus_pct=("q8_game_any_30plus", lambda s: round(100.0 * s.mean(), 1)),
            q8_team_30plus_pct=("q8_team_any_30plus", lambda s: round(100.0 * s.mean(), 1)),
            q8_opp_30plus_pct=("q8_opp_any_30plus", lambda s: round(100.0 * s.mean(), 1)),
            avg_team_max_pts=("team_max_pts", lambda s: round(float(s.mean()), 1)),
            avg_opp_max_pts=("opp_max_pts", lambda s: round(float(s.mean()), 1)),
            q9_any_5plus_3pm_pct=("q9_game_any_5plus_3pm", lambda s: round(100.0 * s.mean(), 1)),
            q9_team_5plus_3pm_pct=("q9_team_any_5plus_3pm", lambda s: round(100.0 * s.mean(), 1)),
            q9_opp_5plus_3pm_pct=("q9_opp_any_5plus_3pm", lambda s: round(100.0 * s.mean(), 1)),
            avg_team_max_fg3m=("team_max_fg3m", lambda s: round(float(s.mean()), 2)),
            avg_opp_max_fg3m=("opp_max_fg3m", lambda s: round(float(s.mean()), 2)),
            q10_loser_25plus_pct=("q10_game_loser_25plus", lambda s: round(100.0 * s.mean(), 1)),
            q10_team_25plus_pct=("q10_team_25plus", lambda s: round(100.0 * s.mean(), 1)),
            q10_opp_25plus_pct=("q10_opp_25plus", lambda s: round(100.0 * s.mean(), 1)),
        )
        .sort_values("team")
        .reset_index(drop=True)
    )
    return summary


def build_team_recent_tables(
    games_master: pd.DataFrame,
    team_box: pd.DataFrame,
    player_box: pd.DataFrame,
    *,
    n_games: int = DEFAULT_RECENT_WINDOW,
    season: str | None = None,
    teams: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract each team's last `n_games` games and a 30-team summary for Q1–Q10."""
    logs = build_team_game_logs(
        games_master,
        team_box,
        player_box,
        season=season,
        teams=teams,
    )

    recent_games = logs.groupby("team", group_keys=False).tail(n_games).copy()
    recent_games.insert(
        1,
        "game_rank_recent",
        (recent_games.groupby("team").cumcount(ascending=False) + 1).astype("int16"),
    )
    recent_games = recent_games.reset_index(drop=True)
    summary = summarize_team_window(recent_games)
    return recent_games, summary


def export_team_recent(
    *,
    n_games: int = DEFAULT_RECENT_WINDOW,
    season: str | None = None,
    teams: list[str] | None = None,
    output_dir: Path = PROCESSED_DIR,
    export_csv: bool = True,
    master_path: Path = GAMES_MASTER_PATH,
    team_box_path: Path = TEAM_BOX_PATH,
    player_box_path: Path = PLAYER_BOX_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """Load processed tables, extract last N games per team, and write Parquet/CSV outputs."""
    for p in (master_path, team_box_path, player_box_path):
        if not p.exists():
            raise FileNotFoundError(f"Required processed table missing: {p}")

    gm = pd.read_parquet(master_path)
    tb = pd.read_parquet(team_box_path)
    pb = pd.read_parquet(player_box_path)

    games_df, summary_df = build_team_recent_tables(
        gm, tb, pb, n_games=n_games, season=season, teams=teams
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    games_pq = output_dir / f"team_last{n_games}_games.parquet"
    summary_pq = output_dir / f"team_last{n_games}_summary.parquet"
    games_df.to_parquet(games_pq, index=False, engine="pyarrow")
    summary_df.to_parquet(summary_pq, index=False, engine="pyarrow")
    written["games_parquet"] = games_pq
    written["summary_parquet"] = summary_pq

    if export_csv:
        games_csv = output_dir / f"team_last{n_games}_games.csv"
        summary_csv = output_dir / f"team_last{n_games}_summary.csv"
        games_df.to_csv(games_csv, index=False)
        summary_df.to_csv(summary_csv, index=False)
        written["games_csv"] = games_csv
        written["summary_csv"] = summary_csv

    logger.info(
        "Exported last-%d games for %d teams (%d game rows) to %s",
        n_games,
        len(summary_df),
        len(games_df),
        output_dir,
    )
    return games_df, summary_df, written
