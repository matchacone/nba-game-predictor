"""Timezone normalization (America/New_York), season parsing, and canonical game keys."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd

from config import EASTERN_TZ

ET_ZONE = ZoneInfo(EASTERN_TZ)


def season_str_to_end_year(season: str) -> int:
    """Convert '2021-22' -> 2022 (SportsDataverse season year convention)."""
    s = season.strip()
    if "-" in s:
        start_yr_str, end_short = s.split("-", 1)
        start_yr = int(start_yr_str)
        expected_end = start_yr + 1
        if len(end_short) == 2 and int(end_short) != expected_end % 100:
            raise ValueError(f"Invalid season string: {season!r}")
        if len(end_short) == 4 and int(end_short) != expected_end:
            raise ValueError(f"Invalid season string: {season!r}")
        return expected_end
    yr = int(s)
    if yr < 1947 or yr > 2100:
        raise ValueError(f"Invalid season year: {season!r}")
    return yr


def end_year_to_season_str(end_year: int) -> str:
    """Convert 2022 -> '2021-22'."""
    start_year = end_year - 1
    return f"{start_year}-{end_year % 100:02d}"


def iter_season_end_years(start_season: str, end_season: str) -> list[int]:
    """Return inclusive list of SportsDataverse season end years."""
    start_yr = season_str_to_end_year(start_season)
    end_yr = season_str_to_end_year(end_season)
    if end_yr < start_yr:
        raise ValueError(
            f"end_season ({end_season}) must be >= start_season ({start_season})"
        )
    return list(range(start_yr, end_yr + 1))


def season_str_from_date_et(game_date_et: str) -> str:
    """Infer NBA season string ('YYYY-YY') from an ET calendar date ('YYYY-MM-DD').

    NBA seasons start in October (month >= 10 -> start_year = year, else year - 1).
    """
    dt = datetime.strptime(game_date_et[:10], "%Y-%m-%d")
    start_year = dt.year if dt.month >= 10 else dt.year - 1
    return end_year_to_season_str(start_year + 1)


def to_eastern_timestamp(value: str | datetime | pd.Timestamp) -> pd.Timestamp:
    """Convert a timestamp (UTC, tz-aware, or ISO string) to America/New_York."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        # Assume UTC for naive ISO timestamps with time component; caller should pass
        # date-only strings to to_game_date_et directly.
        ts = ts.tz_localize("UTC")
    return ts.tz_convert(ET_ZONE)


def to_game_date_et(value: str | datetime | pd.Timestamp) -> str:
    """Convert a date or timestamp into canonical ET date string 'YYYY-MM-DD'."""
    if isinstance(value, str):
        s = value.strip()
        # Pure date string (YYYY-MM-DD) is already a calendar date
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            return s
        # Slash format MM/DD/YYYY (common in Kaggle odds / NBA injury reports)
        if len(s) <= 10 and "/" in s:
            return pd.to_datetime(s).strftime("%Y-%m-%d")
        ts = pd.Timestamp(s)
        if ts.tzinfo is not None:
            return ts.tz_convert(ET_ZONE).strftime("%Y-%m-%d")
        # If timestamp has a non-midnight time component without tz, assume UTC
        if ts.hour != 0 or ts.minute != 0 or ts.second != 0:
            return ts.tz_localize("UTC").tz_convert(ET_ZONE).strftime("%Y-%m-%d")
        return ts.strftime("%Y-%m-%d")

    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        return ts.tz_convert(ET_ZONE).strftime("%Y-%m-%d")
    return ts.strftime("%Y-%m-%d")


def series_to_game_date_et(series: pd.Series) -> pd.Series:
    """Vectorized conversion of a datetime/object Series to 'YYYY-MM-DD' in ET."""
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert(ET_ZONE).dt.strftime("%Y-%m-%d")
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.strftime("%Y-%m-%d")
    return series.map(lambda v: to_game_date_et(v) if pd.notna(v) else None)


def make_game_key(game_date_et: str, home_team: str, away_team: str) -> str:
    """Construct canonical game key: '{game_date_et}_{home_team}_{away_team}'."""
    return f"{game_date_et}_{home_team}_{away_team}"


def now_et() -> datetime:
    """Current wall-clock time in America/New_York."""
    return datetime.now(ET_ZONE)
