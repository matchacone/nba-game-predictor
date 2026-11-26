"""Local historical NBA betting odds ingestion and multiplicative de-vigging.

Loads Kaggle historical NBA odds CSV/Parquet files from data/raw/odds/ using
configurable column mappings in config.py, converts American or decimal moneylines
into raw implied and multiplicatively de-vigged fair probabilities, and merges
cleanly onto games_master.parquet via canonical game_key.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config import GAMES_MASTER_PATH, ODDS_COLUMN_CANDIDATES
from src.utils.storage import GAMES_MASTER_SCHEMA, write_parquet
from src.utils.teams import normalize_team_code
from src.utils.time_utils import make_game_key, series_to_game_date_et

logger = logging.getLogger(__name__)


def moneyline_to_implied_prob(
    odds: float | int | None,
    *,
    odds_format: str = "auto",
) -> float:
    """Convert a single American or Decimal moneyline into raw implied probability.

    Returns np.nan for missing or invalid odds values.
    """
    if odds is None or pd.isna(odds):
        return float("nan")
    try:
        val = float(odds)
    except (TypeError, ValueError):
        return float("nan")

    if not np.isfinite(val) or val == 0.0:
        return float("nan")

    fmt = odds_format.lower().strip()
    if fmt == "auto":
        # American odds have |odds| >= 100; decimal odds are > 1.0 and < 100.0
        if abs(val) >= 100.0:
            fmt = "american"
        elif 1.0 < val < 100.0:
            fmt = "decimal"
        else:
            return float("nan")

    if fmt == "american":
        if val <= -100.0:
            return (-val) / ((-val) + 100.0)
        if val >= 100.0:
            return 100.0 / (val + 100.0)
        return float("nan")

    if fmt == "decimal":
        if val <= 1.0:
            return float("nan")
        return 1.0 / val

    raise ValueError(f"Unsupported odds_format: {odds_format!r}")


def devig_multiplicative(
    p_raw_home: float,
    p_raw_away: float,
) -> float:
    """Compute multiplicatively de-vigged fair home win probability.

    p_fair_home = p_raw_home / (p_raw_home + p_raw_away)
    """
    if pd.isna(p_raw_home) or pd.isna(p_raw_away):
        return float("nan")
    if p_raw_home <= 0.0 or p_raw_away <= 0.0:
        return float("nan")
    denom = p_raw_home + p_raw_away
    if denom <= 0.0:
        return float("nan")
    return float(p_raw_home / denom)


def devig_moneyline_pair(
    home_ml: float | int | None,
    away_ml: float | int | None,
    *,
    odds_format: str = "auto",
) -> float:
    """Convert home/away moneylines to multiplicatively de-vigged fair home probability."""
    p_h = moneyline_to_implied_prob(home_ml, odds_format=odds_format)
    p_a = moneyline_to_implied_prob(away_ml, odds_format=odds_format)
    return devig_multiplicative(p_h, p_a)


def resolve_odds_columns(
    columns: list[str],
    column_overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    """Match source file columns against config.ODDS_COLUMN_CANDIDATES (case-insensitive)."""
    lower_to_actual = {c.strip().lower(): c for c in columns}
    resolved: dict[str, str] = {}

    if column_overrides:
        for canonical, src_col in column_overrides.items():
            if src_col in columns:
                resolved[canonical] = src_col
            elif src_col.strip().lower() in lower_to_actual:
                resolved[canonical] = lower_to_actual[src_col.strip().lower()]
            else:
                raise KeyError(
                    f"Configured override column {src_col!r} for {canonical!r} not found in {columns}"
                )

    for canonical, candidates in ODDS_COLUMN_CANDIDATES.items():
        if canonical in resolved:
            continue
        for cand in candidates:
            actual = lower_to_actual.get(cand.lower())
            if actual is not None:
                resolved[canonical] = actual
                break

    return resolved


def load_historical_odds_file(
    path: Path | str,
    *,
    odds_format: str = "auto",
    column_overrides: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Load, normalize, and de-vig a local historical NBA odds CSV or Parquet file.

    Returns a deduplicated DataFrame keyed by canonical `game_key` with columns:
      game_key, p_fair_home_open, p_fair_home_close, spread_home_close, total_close
    """
    fpath = Path(path)
    if not fpath.exists():
        raise FileNotFoundError(f"Historical odds file not found: {fpath}")

    if fpath.suffix.lower() in {".parquet", ".pq"}:
        raw = pd.read_parquet(fpath)
    elif fpath.suffix.lower() in {".csv", ".tsv"}:
        sep = "\t" if fpath.suffix.lower() == ".tsv" else ","
        raw = pd.read_csv(fpath, sep=sep)
    else:
        raise ValueError(f"Unsupported odds file extension: {fpath.suffix}")

    col_map = resolve_odds_columns(list(raw.columns), column_overrides=column_overrides)
    logger.info("Resolved historical odds columns from %s: %s", fpath.name, col_map)

    for req in ("game_date", "home_team", "away_team"):
        if req not in col_map:
            raise KeyError(
                f"Required column {req!r} could not be inferred from {list(raw.columns)}. "
                f"Add it to ODDS_COLUMN_CANDIDATES in config.py."
            )

    df = pd.DataFrame()
    df["game_date_et"] = series_to_game_date_et(raw[col_map["game_date"]])
    df["home_team"] = raw[col_map["home_team"]].map(normalize_team_code)
    df["away_team"] = raw[col_map["away_team"]].map(normalize_team_code)

    # Opening moneyline -> p_fair_home_open
    if "home_ml_open" in col_map and "away_ml_open" in col_map:
        df["p_fair_home_open"] = [
            devig_moneyline_pair(h, a, odds_format=odds_format)
            for h, a in zip(raw[col_map["home_ml_open"]], raw[col_map["away_ml_open"]])
        ]
    else:
        df["p_fair_home_open"] = np.nan

    # Closing moneyline -> p_fair_home_close
    if "home_ml_close" in col_map and "away_ml_close" in col_map:
        df["p_fair_home_close"] = [
            devig_moneyline_pair(h, a, odds_format=odds_format)
            for h, a in zip(raw[col_map["home_ml_close"]], raw[col_map["away_ml_close"]])
        ]
    else:
        df["p_fair_home_close"] = np.nan

    # Closing spread (home perspective: negative means home is favored)
    if "spread_home_close" in col_map:
        spread_vals = pd.to_numeric(raw[col_map["spread_home_close"]], errors="coerce")
        if "whos_favored" in col_map:
            fav = raw[col_map["whos_favored"]].astype(str).str.strip().str.lower()
            # Kaggle datasets with whos_favored store spread as positive magnitude
            signed = spread_vals.abs()
            spread_vals = np.where(
                fav == "home",
                -signed,
                np.where(fav == "away", signed, spread_vals),
            )
        df["spread_home_close"] = pd.to_numeric(spread_vals, errors="coerce")
    else:
        df["spread_home_close"] = np.nan

    # Closing total
    if "total_close" in col_map:
        df["total_close"] = pd.to_numeric(raw[col_map["total_close"]], errors="coerce")
    else:
        df["total_close"] = np.nan

    # Drop rows with unmapped teams or invalid dates (e.g., All-Star / exhibition rows)
    valid_mask = (
        df["game_date_et"].notna()
        & df["home_team"].notna()
        & df["away_team"].notna()
    )
    dropped = int((~valid_mask).sum())
    if dropped > 0:
        logger.info("Dropped %d odds rows with unmapped teams or missing dates", dropped)
    df = df[valid_mask].copy()

    df["game_key"] = [
        make_game_key(d, h, a)
        for d, h, a in zip(df["game_date_et"], df["home_team"], df["away_team"])
    ]

    # Deduplicate by game_key (if multiple bookmakers/rows exist for a game, take mean)
    odds_cols = [
        "p_fair_home_open",
        "p_fair_home_close",
        "spread_home_close",
        "total_close",
    ]
    agg = df.groupby("game_key", as_index=False)[odds_cols].mean()
    logger.info("Normalized %d unique games from %s", len(agg), fpath.name)
    return agg


def ingest_historical_odds_into_master(
    odds_path: Path | str,
    *,
    master_path: Path = GAMES_MASTER_PATH,
    odds_format: str = "auto",
    mirror_sqlite: bool | None = None,
) -> dict[str, int | float]:
    """Load historical odds, join onto games_master.parquet on game_key, and persist."""
    if not master_path.exists():
        raise FileNotFoundError(
            f"{master_path} does not exist. Run `python cli.py backfill` first."
        )

    odds_df = load_historical_odds_file(odds_path, odds_format=odds_format)
    master = pd.read_parquet(master_path)

    odds_cols = [
        "p_fair_home_open",
        "p_fair_home_close",
        "spread_home_close",
        "total_close",
    ]

    merged = master.merge(
        odds_df,
        on="game_key",
        how="left",
        suffixes=("", "_new"),
    )

    # Update odds columns where new data is non-null (preserves previously merged seasons)
    for col in odds_cols:
        new_col = f"{col}_new"
        if new_col in merged.columns:
            merged[col] = merged[new_col].combine_first(merged[col])
            merged = merged.drop(columns=[new_col])

    write_parquet(
        merged,
        master_path,
        GAMES_MASTER_SCHEMA,
        sort_by=["game_date_et", "game_key"],
        sqlite_table="games_master",
        mirror_sqlite=mirror_sqlite,
    )

    matched = int(merged["game_key"].isin(odds_df["game_key"]).sum())
    total_master = len(merged)
    rate = (100.0 * matched / total_master) if total_master > 0 else 0.0
    logger.info(
        "Odds merge complete: %d / %d master games matched (%.2f%%)",
        matched,
        total_master,
        rate,
    )
    return {
        "odds_rows": len(odds_df),
        "master_games": total_master,
        "matched_games": matched,
        "match_rate_pct": round(rate, 2),
    }
