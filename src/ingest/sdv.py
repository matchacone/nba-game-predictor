"""SportsDataverse GitHub Releases downloader and loader for historical NBA data.

Downloads seasonal Parquet releases from `sportsdataverse/sportsdataverse-data`:
  - espn_nba_schedules/nba_schedule_{year}.parquet
  - espn_nba_team_boxscores/team_box_{year}.parquet
  - espn_nba_player_boxscores/player_box_{year}.parquet
  - espn_nba_pbp/play_by_play_{year}.parquet
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from config import SDV_BASE_URL, SDV_RAW_DIR, SDV_RELEASES
from src.utils.http import download_file
from src.utils.time_utils import end_year_to_season_str, iter_season_end_years

logger = logging.getLogger(__name__)


def sdv_asset_url(kind: str, end_year: int) -> tuple[str, Path]:
    """Return (download_url, local_cache_path) for a SportsDataverse seasonal Parquet asset."""
    if kind not in SDV_RELEASES:
        raise ValueError(f"Unknown SDV asset kind: {kind!r}")
    tag, template = SDV_RELEASES[kind]
    filename = template.format(year=end_year)
    url = f"{SDV_BASE_URL}/{tag}/{filename}"
    dest = SDV_RAW_DIR / filename
    return url, dest


def download_sdv_season(end_year: int, *, force: bool = False) -> dict[str, Path]:
    """Download all four SDV Parquet files for a single season end year (e.g., 2025 -> 2024-25)."""
    paths: dict[str, Path] = {}
    for kind in ("schedule", "team_box", "player_box", "pbp"):
        url, dest = sdv_asset_url(kind, end_year)
        paths[kind] = download_file(url, dest, force=force)
    return paths


def load_sdv_season(end_year: int, *, force: bool = False) -> dict[str, pd.DataFrame]:
    """Download (if needed) and read all four SDV Parquet tables for one season."""
    season_str = end_year_to_season_str(end_year)
    logger.info("Loading SportsDataverse data for season %s (year=%d)", season_str, end_year)
    paths = download_sdv_season(end_year, force=force)
    return {kind: pd.read_parquet(path) for kind, path in paths.items()}


def download_sdv_range(
    start_season: str,
    end_season: str,
    *,
    force: bool = False,
) -> dict[int, dict[str, Path]]:
    """Download SDV Parquet releases for all seasons in [start_season, end_season]."""
    years = iter_season_end_years(start_season, end_season)
    result: dict[int, dict[str, Path]] = {}
    for yr in years:
        result[yr] = download_sdv_season(yr, force=force)
    return result
