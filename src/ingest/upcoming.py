"""Upcoming NBA slate odds (The Odds API) and official injury report (nbainjuries)."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from statistics import mean
from typing import Any

import numpy as np
import pandas as pd
import requests

from config import (
    HTTP_TIMEOUT_SEC,
    THE_ODDS_API_BASE_URL,
    THE_ODDS_API_KEY,
    THE_ODDS_API_MARKETS,
    THE_ODDS_API_ODDS_FORMAT,
    THE_ODDS_API_REGIONS,
    THE_ODDS_API_SPORT,
)
from src.ingest.odds_historical import devig_moneyline_pair
from src.utils.http import retry_with_backoff
from src.utils.storage import UPCOMING_INJURIES_SCHEMA, UPCOMING_SLATE_SCHEMA
from src.utils.teams import normalize_team_code
from src.utils.time_utils import make_game_key, now_et, to_eastern_timestamp, to_game_date_et

logger = logging.getLogger(__name__)

# Normalize NBA official injury report statuses to {Active, Questionable, Doubtful, Out}
INJURY_STATUS_MAP: dict[str, str] = {
    "available": "Active",
    "active": "Active",
    "probable": "Active",
    "questionable": "Questionable",
    "doubtful": "Doubtful",
    "out": "Out",
}


def normalize_injury_status(raw_status: str | None) -> str:
    """Map raw NBA injury report status to canonical {Active, Questionable, Doubtful, Out}."""
    if raw_status is None or pd.isna(raw_status):
        return "Active"
    key = str(raw_status).strip().lower()
    return INJURY_STATUS_MAP.get(key, str(raw_status).strip().title())


def parse_odds_api_events(
    events: list[dict[str, Any]],
    *,
    target_date_et: str | None = None,
    fetched_at_et: str | None = None,
) -> pd.DataFrame:
    """Parse raw The Odds API JSON events into consensus de-vigged upcoming_slate rows."""
    fetched_ts = fetched_at_et or now_et().isoformat(timespec="seconds")
    rows: list[dict[str, Any]] = []

    for ev in events:
        home_raw = ev.get("home_team")
        away_raw = ev.get("away_team")
        home = normalize_team_code(home_raw)
        away = normalize_team_code(away_raw)
        if not home or not away:
            logger.debug("Skipping non-NBA event: %s vs %s", away_raw, home_raw)
            continue

        commence = ev.get("commence_time")
        if not commence:
            continue
        tipoff_ts = to_eastern_timestamp(commence)
        game_date_et = tipoff_ts.strftime("%Y-%m-%d")

        if target_date_et and game_date_et != target_date_et:
            continue

        p_fair_list: list[float] = []
        spread_list: list[float] = []
        total_list: list[float] = []
        bookmakers = ev.get("bookmakers", []) or []

        for bm in bookmakers:
            for market in bm.get("markets", []) or []:
                mkey = market.get("key")
                outcomes = market.get("outcomes", []) or []
                if mkey == "h2h":
                    home_price = None
                    away_price = None
                    for o in outcomes:
                        oc = normalize_team_code(o.get("name"))
                        if oc == home:
                            home_price = o.get("price")
                        elif oc == away:
                            away_price = o.get("price")
                    p_fair = devig_moneyline_pair(
                        home_price,
                        away_price,
                        odds_format=THE_ODDS_API_ODDS_FORMAT,
                    )
                    if not pd.isna(p_fair):
                        p_fair_list.append(p_fair)

                elif mkey == "spreads":
                    for o in outcomes:
                        if normalize_team_code(o.get("name")) == home:
                            pt = o.get("point")
                            if pt is not None:
                                spread_list.append(float(pt))
                            break

                elif mkey == "totals":
                    for o in outcomes:
                        if str(o.get("name", "")).strip().lower() == "over":
                            pt = o.get("point")
                            if pt is not None:
                                total_list.append(float(pt))
                            break

        rows.append(
            {
                "game_key": make_game_key(game_date_et, home, away),
                "game_date_et": game_date_et,
                "tipoff_et": tipoff_ts.isoformat(timespec="seconds"),
                "home_team": home,
                "away_team": away,
                "p_fair_home": mean(p_fair_list) if p_fair_list else np.nan,
                "spread_home": mean(spread_list) if spread_list else np.nan,
                "total": mean(total_list) if total_list else np.nan,
                "bookmaker_count": len(bookmakers),
                "fetched_at_et": fetched_ts,
            }
        )

    if not rows:
        return pd.DataFrame(columns=list(UPCOMING_SLATE_SCHEMA.keys()))
    return pd.DataFrame(rows)


def fetch_upcoming_slate(
    *,
    api_key: str | None = None,
    only_today_et: bool = True,
) -> pd.DataFrame:
    """Fetch upcoming NBA moneylines, spreads, and totals from The Odds API."""
    key = (api_key or THE_ODDS_API_KEY).strip()
    if not key:
        raise ValueError(
            "THE_ODDS_API_KEY is not set. Add it to your .env file (see .env.example)."
        )

    url = f"{THE_ODDS_API_BASE_URL}/sports/{THE_ODDS_API_SPORT}/odds"
    params = {
        "apiKey": key,
        "regions": THE_ODDS_API_REGIONS,
        "markets": THE_ODDS_API_MARKETS,
        "oddsFormat": THE_ODDS_API_ODDS_FORMAT,
    }

    def _call() -> list[dict[str, Any]]:
        resp = requests.get(url, params=params, timeout=HTTP_TIMEOUT_SEC)
        resp.raise_for_status()
        remaining = resp.headers.get("x-requests-remaining")
        if remaining is not None:
            logger.info("The Odds API requests remaining: %s", remaining)
        return resp.json()

    events = retry_with_backoff(
        _call,
        retryable_exceptions=(requests.RequestException,),
        description="The Odds API basketball_nba/odds",
    )
    today_et = now_et().strftime("%Y-%m-%d") if only_today_et else None
    df = parse_odds_api_events(events, target_date_et=today_et)
    logger.info("Fetched %d upcoming NBA games from The Odds API", len(df))
    return df


def _parse_matchup_to_game_key(game_date_et: str, matchup: str | None) -> str | None:
    """Convert injury report matchup string like 'BOS@LAL' to canonical game_key."""
    if not matchup or pd.isna(matchup):
        return None
    s = str(matchup).strip()
    if "@" not in s:
        return None
    away_raw, home_raw = s.split("@", 1)
    away = normalize_team_code(away_raw)
    home = normalize_team_code(home_raw)
    if not home or not away:
        return None
    return make_game_key(game_date_et, home, away)


def fetch_latest_injuries(
    *,
    reference_et: datetime | None = None,
    lookback_hours: int = 24,
) -> pd.DataFrame:
    """Fetch the latest official NBA injury report via the `nbainjuries` package.

    Searches backward from `reference_et` (default: now in ET) in 30-minute steps
    to locate the most recently published official NBA injury PDF.
    """
    empty = pd.DataFrame(columns=list(UPCOMING_INJURIES_SCHEMA.keys()))

    try:
        from nbainjuries import injury  # Lazy import (requires JVM / JAVA_HOME)
    except Exception as exc:
        logger.warning(
            "Unable to import `nbainjuries` (Java/JVM is required by tabula-py/jpype): %s. "
            "Returning empty upcoming_injuries table. Install OpenJDK and set JAVA_HOME to enable.",
            exc,
        )
        return empty

    ref = reference_et or now_et()
    # nbainjuries expects naive datetime in ET (reports published on :00 / :30 marks)
    naive_ref = ref.replace(tzinfo=None)
    minute_floor = 30 if naive_ref.minute >= 30 else 0
    candidate = naive_ref.replace(minute=minute_floor, second=0, microsecond=0)

    steps = lookback_hours * 2
    found_ts: datetime | None = None
    raw_df: pd.DataFrame | None = None

    for _ in range(steps):
        try:
            if injury.check_reportvalid(candidate):
                raw_df = injury.get_reportdata(candidate, return_df=True)
                found_ts = candidate
                break
        except Exception as exc:
            logger.debug("Injury report check failed for %s: %s", candidate, exc)
        candidate -= timedelta(minutes=30)

    if raw_df is None or raw_df.empty or found_ts is None:
        logger.warning(
            "No valid official NBA injury report found within the past %d hours.",
            lookback_hours,
        )
        return empty

    report_ts_et = found_ts.strftime("%Y-%m-%dT%H:%M:%S")
    rows: list[dict[str, Any]] = []
    for _, r in raw_df.iterrows():
        team = normalize_team_code(r.get("Team"))
        player_name = str(r.get("Player Name", "")).strip()
        if not team or not player_name or player_name.lower() == "nan":
            continue
        raw_date = r.get("Game Date")
        gdate = to_game_date_et(str(raw_date)) if pd.notna(raw_date) and str(raw_date).strip() else ref.strftime("%Y-%m-%d")
        gkey = _parse_matchup_to_game_key(gdate, r.get("Matchup"))
        raw_status = str(r.get("Current Status", "")).strip()
        rows.append(
            {
                "game_key": gkey if gkey else pd.NA,
                "game_date_et": gdate,
                "team": team,
                "player_name": player_name,
                "status": normalize_injury_status(raw_status),
                "raw_status": raw_status,
                "reason": str(r.get("Reason", "")).strip(),
                "report_timestamp_et": report_ts_et,
            }
        )

    logger.info(
        "Fetched %d injury records from official report at %s ET",
        len(rows),
        report_ts_et,
    )
    return pd.DataFrame(rows) if rows else empty
