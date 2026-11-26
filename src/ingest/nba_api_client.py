"""Incremental NBA data client using nba_api V3 endpoints only.

Endpoints used (strictly V3 — no deprecated V2 endpoints):
  - LeagueGameFinder
  - BoxScoreSummaryV3
  - BoxScoreTraditionalV3
  - PlayByPlayV3

Enforces polite jittered rate limiting (0.8s–1.2s), exponential backoff retries,
and local raw JSON caching under data/raw/nba_api/ so completed games are never re-fetched.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from nba_api.stats.endpoints import (
    BoxScoreSummaryV3,
    BoxScoreTraditionalV3,
    LeagueGameFinder,
    PlayByPlayV3,
)

from config import NBA_API_RAW_DIR
from src.utils.http import PoliteRateLimiter, retry_with_backoff
from src.utils.teams import normalize_team_code
from src.utils.time_utils import make_game_key, to_game_date_et

logger = logging.getLogger(__name__)


def _season_type_from_nba_game_id(game_id: str) -> str | None:
    """Infer canonical season_type from official 10-digit NBA game_id prefix.

    Prefixes:
      '002' -> regular season
      '004' -> playoffs
      '005' -> play-in tournament
      '001' -> preseason (excluded)
      '003' -> All-Star (excluded)
      '006' -> NBA Cup Final / exhibition (excluded)
    """
    gid = str(game_id).strip()
    if gid.startswith("002"):
        return "regular"
    if gid.startswith("004"):
        return "playoffs"
    if gid.startswith("005"):
        return "playin"
    return None


class NBAApiV3Client:
    """Polite, cached client for nba_api V3 endpoints."""

    def __init__(self, cache_dir: Path = NBA_API_RAW_DIR) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.limiter = PoliteRateLimiter()

    def _read_cache(self, path: Path) -> Any | None:
        if path.exists() and path.stat().st_size > 0:
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def _write_cache(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(payload, f)
        tmp.replace(path)

    def fetch_league_games(
        self,
        *,
        season_nullable: str | None = None,
        date_from_et: str | None = None,
        date_to_et: str | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Query LeagueGameFinder for NBA games (league_id='00').

        date_from_et / date_to_et should be 'YYYY-MM-DD' (converted to 'MM/DD/YYYY').
        """
        cache_path: Path | None = None
        if season_nullable and not date_from_et and not date_to_et:
            cache_path = self.cache_dir / f"league_game_finder_{season_nullable}.json"
            if use_cache:
                cached = self._read_cache(cache_path)
                if cached is not None:
                    return pd.DataFrame(cached)

        kwargs: dict[str, Any] = {"league_id_nullable": "00", "timeout": 45}
        if season_nullable:
            kwargs["season_nullable"] = season_nullable
        if date_from_et:
            kwargs["date_from_nullable"] = pd.to_datetime(date_from_et).strftime("%m/%d/%Y")
        if date_to_et:
            kwargs["date_to_nullable"] = pd.to_datetime(date_to_et).strftime("%m/%d/%Y")

        def _call() -> pd.DataFrame:
            self.limiter.wait()
            ep = LeagueGameFinder(**kwargs)
            dfs = ep.get_data_frames()
            return dfs[0] if dfs else pd.DataFrame()

        df = retry_with_backoff(_call, description=f"LeagueGameFinder({kwargs})")
        if cache_path is not None and len(df) > 0:
            self._write_cache(cache_path, df.to_dict(orient="records"))
        return df

    def build_nba_game_id_map(self, seasons: list[str], *, use_cache: bool = True) -> dict[str, str]:
        """Build a mapping of canonical game_key -> 10-digit nba_game_id for given seasons."""
        mapping: dict[str, str] = {}
        for season in seasons:
            try:
                df = self.fetch_league_games(season_nullable=season, use_cache=use_cache)
            except Exception as exc:
                logger.warning("Could not fetch LeagueGameFinder for %s: %s", season, exc)
                continue
            if df.empty:
                continue
            for _, row in df.iterrows():
                matchup = str(row.get("MATCHUP", ""))
                # Home team rows contain " vs. "
                if " vs. " not in matchup:
                    continue
                gid = str(row["GAME_ID"]).strip()
                if _season_type_from_nba_game_id(gid) is None:
                    continue
                parts = matchup.split(" vs. ")
                if len(parts) != 2:
                    continue
                home = normalize_team_code(parts[0])
                away = normalize_team_code(parts[1])
                if not home or not away:
                    continue
                gdate = to_game_date_et(str(row["GAME_DATE"]))
                mapping[make_game_key(gdate, home, away)] = gid
        return mapping

    def fetch_boxscore_summary_v3(self, game_id: str) -> dict[str, list[dict[str, Any]]]:
        """Fetch BoxScoreSummaryV3 datasets for a completed game, with local JSON caching."""
        gid = str(game_id).strip()
        cache_path = self.cache_dir / f"boxscore_summary_v3_{gid}.json"
        cached = self._read_cache(cache_path)
        if cached is not None:
            return cached

        def _call() -> dict[str, list[dict[str, Any]]]:
            self.limiter.wait()
            ep = BoxScoreSummaryV3(game_id=gid, timeout=45)
            dfs = ep.get_data_frames()
            # Dataset indices verified against nba_api 1.12:
            # df[0]=GameSummary, df[4]=LineScore, df[7]=OtherStats
            return {
                "game_summary": dfs[0].to_dict(orient="records") if len(dfs) > 0 else [],
                "line_score": dfs[4].to_dict(orient="records") if len(dfs) > 4 else [],
                "other_stats": dfs[7].to_dict(orient="records") if len(dfs) > 7 else [],
            }

        data = retry_with_backoff(_call, description=f"BoxScoreSummaryV3({gid})")
        # Only cache if game is Final (gameStatus == 3)
        summary = data.get("game_summary", [])
        if summary and int(summary[0].get("gameStatus", 0)) == 3:
            self._write_cache(cache_path, data)
        return data

    def fetch_boxscore_traditional_v3(self, game_id: str) -> dict[str, list[dict[str, Any]]]:
        """Fetch BoxScoreTraditionalV3 datasets for a completed game, with local JSON caching."""
        gid = str(game_id).strip()
        cache_path = self.cache_dir / f"boxscore_traditional_v3_{gid}.json"
        cached = self._read_cache(cache_path)
        if cached is not None:
            return cached

        def _call() -> dict[str, list[dict[str, Any]]]:
            self.limiter.wait()
            ep = BoxScoreTraditionalV3(game_id=gid, timeout=45)
            dfs = ep.get_data_frames()
            # df[0]=PlayerStats, df[1]=StartersBench, df[2]=TeamStats
            return {
                "player_stats": dfs[0].to_dict(orient="records") if len(dfs) > 0 else [],
                "team_stats": dfs[2].to_dict(orient="records") if len(dfs) > 2 else [],
            }

        data = retry_with_backoff(_call, description=f"BoxScoreTraditionalV3({gid})")
        if data.get("team_stats"):
            self._write_cache(cache_path, data)
        return data

    def fetch_play_by_play_v3(self, game_id: str) -> list[dict[str, Any]]:
        """Fetch PlayByPlayV3 actions for a completed game, with local JSON caching."""
        gid = str(game_id).strip()
        cache_path = self.cache_dir / f"play_by_play_v3_{gid}.json"
        cached = self._read_cache(cache_path)
        if cached is not None:
            return cached

        def _call() -> list[dict[str, Any]]:
            self.limiter.wait()
            ep = PlayByPlayV3(game_id=gid, timeout=45)
            dfs = ep.get_data_frames()
            return dfs[0].to_dict(orient="records") if dfs else []

        data = retry_with_backoff(_call, description=f"PlayByPlayV3({gid})")
        if data:
            self._write_cache(cache_path, data)
        return data

    def discover_completed_games(self, date_from_et: str, date_to_et: str) -> list[dict[str, str]]:
        """Return list of newly completed regular/playin/playoff games in [date_from_et, date_to_et]."""
        df = self.fetch_league_games(
            date_from_et=date_from_et,
            date_to_et=date_to_et,
            use_cache=False,
        )
        if df.empty:
            return []

        games: dict[str, dict[str, str]] = {}
        for _, row in df.iterrows():
            # LeagueGameFinder only returns completed games with WL in ('W', 'L')
            wl = str(row.get("WL", "")).strip()
            if wl not in {"W", "L"}:
                continue
            gid = str(row["GAME_ID"]).strip()
            season_type = _season_type_from_nba_game_id(gid)
            if season_type is None:
                continue
            matchup = str(row.get("MATCHUP", ""))
            if " vs. " not in matchup:
                continue
            parts = matchup.split(" vs. ")
            if len(parts) != 2:
                continue
            home = normalize_team_code(parts[0])
            away = normalize_team_code(parts[1])
            if not home or not away:
                continue
            gdate = to_game_date_et(str(row["GAME_DATE"]))
            gkey = make_game_key(gdate, home, away)
            games[gkey] = {
                "game_key": gkey,
                "nba_game_id": gid,
                "game_date_et": gdate,
                "home_team": home,
                "away_team": away,
                "season_type": season_type,
            }
        return sorted(games.values(), key=lambda g: (g["game_date_et"], g["game_key"]))
