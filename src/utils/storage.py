"""Strict schema enforcement, Parquet persistence, and optional SQLite mirroring."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import pandas as pd

from config import (
    ENABLE_SQLITE_MIRROR,
    GAMES_MASTER_PATH,
    PLAYER_BOX_PATH,
    SQLITE_DB_PATH,
    TEAM_BOX_PATH,
    UPCOMING_INJURIES_PATH,
    UPCOMING_SLATE_PATH,
)

logger = logging.getLogger(__name__)

# Strict column schemas in canonical column order
GAMES_MASTER_SCHEMA: dict[str, str] = {
    # Metadata
    "game_key": "string",
    "nba_game_id": "string",
    "season": "string",
    "season_type": "string",
    "game_date_et": "string",
    "home_team": "string",
    "away_team": "string",
    # Score & odds
    "home_pts": "int16",
    "away_pts": "int16",
    "home_q1_pts": "int16",
    "away_q1_pts": "int16",
    "is_overtime": "bool",
    "p_fair_home_open": "float64",
    "p_fair_home_close": "float64",
    "spread_home_close": "float64",
    "total_close": "float64",
    # Raw diagnostic fields
    "dd_player_count": "int16",
    "home_bench_pts": "int16",
    "away_bench_pts": "int16",
    "home_tov": "int16",
    "away_tov": "int16",
    "home_pf": "int16",
    "away_pf": "int16",
    "q4_max_home_margin": "int16",
    "q4_min_home_margin": "int16",
    "max_player_pts": "int16",
    "max_player_fg3m": "int16",
    "loser_max_player_pts": "int16",
    # Exact 10 binary target labels (0/1 int8)
    "y_q1_home_win": "int8",
    "y_q2_two_plus_dd": "int8",
    "y_q3_home_bench_more": "int8",
    "y_q4_home_more_tov": "int8",
    "y_q5_home_more_pf": "int8",
    "y_q6_both_lead_q4": "int8",
    "y_q7_both_q1_25plus": "int8",
    "y_q8_any_30plus": "int8",
    "y_q9_any_5plus_3pm": "int8",
    "y_q10_loser_25plus": "int8",
}

TEAM_BOX_SCHEMA: dict[str, str] = {
    "game_key": "string",
    "game_date_et": "string",
    "season": "string",
    "team": "string",
    "opponent": "string",
    "is_home": "bool",
    "pts": "int16",
    "opp_pts": "int16",
    "q1_pts": "int16",
    "q2_pts": "int16",
    "q3_pts": "int16",
    "q4_pts": "int16",
    "bench_pts": "int16",
    "bench_min": "float32",
    "fgm": "int16",
    "fga": "int16",
    "fg3m": "int16",
    "fg3a": "int16",
    "ftm": "int16",
    "fta": "int16",
    "oreb": "int16",
    "dreb": "int16",
    "reb": "int16",
    "ast": "int16",
    "stl": "int16",
    "blk": "int16",
    "tov": "int16",
    "pf": "int16",
    "possessions_est": "float32",
}

PLAYER_BOX_SCHEMA: dict[str, str] = {
    "game_key": "string",
    "game_date_et": "string",
    "season": "string",
    "team": "string",
    "opponent": "string",
    "is_home": "bool",
    "player_id": "string",
    "player_name": "string",
    "is_starter": "bool",
    "minutes": "float32",
    "pts": "int16",
    "reb": "int16",
    "ast": "int16",
    "stl": "int16",
    "blk": "int16",
    "fgm": "int16",
    "fga": "int16",
    "fg3m": "int16",
    "fg3a": "int16",
    "ftm": "int16",
    "fta": "int16",
    "tov": "int16",
    "pf": "int16",
    "is_double_double": "bool",
}

UPCOMING_SLATE_SCHEMA: dict[str, str] = {
    "game_key": "string",
    "game_date_et": "string",
    "tipoff_et": "string",
    "home_team": "string",
    "away_team": "string",
    "p_fair_home": "float64",
    "spread_home": "float64",
    "total": "float64",
    "bookmaker_count": "int16",
    "fetched_at_et": "string",
}

UPCOMING_INJURIES_SCHEMA: dict[str, str] = {
    "game_key": "string",
    "game_date_et": "string",
    "team": "string",
    "player_name": "string",
    "status": "string",
    "raw_status": "string",
    "reason": "string",
    "report_timestamp_et": "string",
}


def enforce_schema(
    df: pd.DataFrame,
    schema: dict[str, str],
    sort_by: list[str] | None = None,
) -> pd.DataFrame:
    """Select exact schema columns, cast strict dtypes, and sort chronologically."""
    out = df.copy()
    for col, dtype in schema.items():
        if col not in out.columns:
            out[col] = pd.NA
        if dtype == "string":
            out[col] = out[col].astype("string")
        elif dtype == "bool":
            out[col] = out[col].fillna(False).astype("bool")
        elif dtype.startswith("int"):
            out[col] = pd.to_numeric(out[col], errors="raise").astype(dtype)
        elif dtype.startswith("float"):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(dtype)
        else:
            out[col] = out[col].astype(dtype)

    out = out[list(schema.keys())]
    if sort_by:
        valid_sort = [c for c in sort_by if c in out.columns]
        if valid_sort:
            out = out.sort_values(valid_sort, kind="mergesort").reset_index(drop=True)
    return out


def write_parquet(
    df: pd.DataFrame,
    path: Path,
    schema: dict[str, str],
    *,
    sort_by: list[str] | None = None,
    sqlite_table: str | None = None,
    mirror_sqlite: bool | None = None,
) -> pd.DataFrame:
    """Enforce schema, write atomically to Parquet, and optionally mirror to SQLite."""
    typed_df = enforce_schema(df, schema, sort_by=sort_by)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    typed_df.to_parquet(tmp, index=False, engine="pyarrow")
    tmp.replace(path)
    logger.info("Wrote %s (%d rows, %d cols)", path, len(typed_df), len(typed_df.columns))

    should_mirror = ENABLE_SQLITE_MIRROR if mirror_sqlite is None else mirror_sqlite
    if should_mirror and sqlite_table:
        mirror_to_sqlite(typed_df, sqlite_table)
    return typed_df


def mirror_to_sqlite(df: pd.DataFrame, table_name: str, db_path: Path = SQLITE_DB_PATH) -> None:
    """Write a DataFrame to the optional SQLite mirror."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        df.to_sql(table_name, conn, if_exists="replace", index=False)
    logger.info("Mirrored table '%s' to SQLite (%s)", table_name, db_path)


def save_core_tables(
    games_master: pd.DataFrame,
    team_box: pd.DataFrame,
    player_box: pd.DataFrame,
    *,
    mirror_sqlite: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Persist all three historical core Parquet tables with strict schemas."""
    gm = write_parquet(
        games_master,
        GAMES_MASTER_PATH,
        GAMES_MASTER_SCHEMA,
        sort_by=["game_date_et", "game_key"],
        sqlite_table="games_master",
        mirror_sqlite=mirror_sqlite,
    )
    tb = write_parquet(
        team_box,
        TEAM_BOX_PATH,
        TEAM_BOX_SCHEMA,
        sort_by=["game_date_et", "game_key", "is_home"],
        sqlite_table="team_box",
        mirror_sqlite=mirror_sqlite,
    )
    pb = write_parquet(
        player_box,
        PLAYER_BOX_PATH,
        PLAYER_BOX_SCHEMA,
        sort_by=["game_date_et", "game_key", "team", "player_id"],
        sqlite_table="player_box",
        mirror_sqlite=mirror_sqlite,
    )
    return gm, tb, pb


def save_upcoming_tables(
    slate: pd.DataFrame,
    injuries: pd.DataFrame,
    *,
    mirror_sqlite: bool | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Persist upcoming slate and injury report Parquet tables."""
    s_df = write_parquet(
        slate,
        UPCOMING_SLATE_PATH,
        UPCOMING_SLATE_SCHEMA,
        sort_by=["game_date_et", "tipoff_et", "game_key"],
        sqlite_table="upcoming_slate",
        mirror_sqlite=mirror_sqlite,
    )
    i_df = write_parquet(
        injuries,
        UPCOMING_INJURIES_PATH,
        UPCOMING_INJURIES_SCHEMA,
        sort_by=["game_date_et", "team", "player_name"],
        sqlite_table="upcoming_injuries",
        mirror_sqlite=mirror_sqlite,
    )
    return s_df, i_df
