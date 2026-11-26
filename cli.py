"""Command-line interface for the NBA Data Ingestion & Label Pipeline.

Subcommands:
  backfill     --start-season 2021-22 --end-season 2026-27 [--force] [--skip-nba-ids] [--sqlite]
  update       [--since YYYY-MM-DD] [--sqlite]
  ingest-odds  --path data/raw/odds/<file.csv> [--odds-format auto|american|decimal] [--sqlite]
  upcoming     [--all-dates] [--sqlite]
  verify       [--spot-checks 3] [--seed 42]
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import timedelta

import pandas as pd

from config import (
    DEFAULT_END_SEASON,
    DEFAULT_START_SEASON,
    GAMES_MASTER_PATH,
    PLAYER_BOX_PATH,
    TEAM_BOX_PATH,
    ensure_directories,
)
from src.ingest.nba_api_client import NBAApiV3Client
from src.ingest.odds_historical import ingest_historical_odds_into_master
from src.ingest.sdv import load_sdv_season
from src.ingest.upcoming import fetch_latest_injuries, fetch_upcoming_slate
from src.transform.labels import build_games_master
from src.transform.normalize import normalize_nba_api_game, normalize_sdv_season
from src.transform.verify import run_verification
from src.utils.storage import save_core_tables, save_upcoming_tables
from src.utils.time_utils import end_year_to_season_str, iter_season_end_years, now_et

logger = logging.getLogger("nba_pipeline")


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def cmd_backfill(args: argparse.Namespace) -> int:
    """Download SportsDataverse Parquet releases and build core historical tables."""
    ensure_directories()
    years = iter_season_end_years(args.start_season, args.end_season)
    seasons = [end_year_to_season_str(y) for y in years]
    logger.info("Starting backfill for seasons: %s", ", ".join(seasons))

    # Preserve any previously ingested historical odds if games_master already exists
    existing_odds = None
    if GAMES_MASTER_PATH.exists():
        prev = pd.read_parquet(GAMES_MASTER_PATH)
        odds_cols = [
            "game_key",
            "p_fair_home_open",
            "p_fair_home_close",
            "spread_home_close",
            "total_close",
        ]
        if all(c in prev.columns for c in odds_cols):
            existing_odds = prev[odds_cols].copy()

    # Optional: resolve official 10-digit nba_game_id via LeagueGameFinder (1 cached call/season)
    nba_id_map: dict[str, str] = {}
    if not args.skip_nba_ids:
        logger.info("Fetching official nba_game_id mapping via nba_api LeagueGameFinder...")
        client = NBAApiV3Client()
        nba_id_map = client.build_nba_game_id_map(seasons, use_cache=not args.force)
        logger.info("Mapped %d canonical game_keys to official nba_game_id", len(nba_id_map))

    all_meta: list[pd.DataFrame] = []
    all_tb: list[pd.DataFrame] = []
    all_pb: list[pd.DataFrame] = []
    all_q4: list[pd.DataFrame] = []

    for yr in years:
        raw = load_sdv_season(yr, force=args.force)
        meta, tb, pb, q4 = normalize_sdv_season(raw, yr, nba_game_id_map=nba_id_map)
        all_meta.append(meta)
        all_tb.append(tb)
        all_pb.append(pb)
        all_q4.append(q4)

    games_meta = pd.concat(all_meta, ignore_index=True).drop_duplicates(subset=["game_key"], keep="last")
    team_box = pd.concat(all_tb, ignore_index=True).drop_duplicates(subset=["game_key", "team"], keep="last")
    player_box = pd.concat(all_pb, ignore_index=True).drop_duplicates(
        subset=["game_key", "team", "player_id"], keep="last"
    )
    q4_margins = pd.concat(all_q4, ignore_index=True).drop_duplicates(subset=["game_key"], keep="last")

    games_master = build_games_master(
        games_meta=games_meta,
        team_box=team_box,
        player_box=player_box,
        q4_margins=q4_margins,
        existing_odds=existing_odds,
    )

    save_core_tables(
        games_master,
        team_box,
        player_box,
        mirror_sqlite=True if args.sqlite else None,
    )
    logger.info("Backfill complete: %d total games stored.", len(games_master))
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    """Incrementally fetch newly completed games via nba_api V3 endpoints."""
    ensure_directories()
    if not GAMES_MASTER_PATH.exists():
        logger.error("No existing games_master.parquet found. Run `python cli.py backfill` first.")
        return 1

    gm_existing = pd.read_parquet(GAMES_MASTER_PATH)
    tb_existing = pd.read_parquet(TEAM_BOX_PATH)
    pb_existing = pd.read_parquet(PLAYER_BOX_PATH)
    existing_keys = set(gm_existing["game_key"].astype(str))

    if args.since:
        date_from = args.since
    else:
        last_date = str(gm_existing["game_date_et"].max())
        date_from = last_date

    date_to = now_et().strftime("%Y-%m-%d")
    logger.info("Checking nba_api V3 for newly completed games from %s to %s (ET)...", date_from, date_to)

    client = NBAApiV3Client()
    discovered = client.discover_completed_games(date_from_et=date_from, date_to_et=date_to)
    new_games = [g for g in discovered if g["game_key"] not in existing_keys]

    if not new_games:
        logger.info("Already up to date. No new completed games found since %s.", date_from)
        return 0

    logger.info("Found %d newly completed game(s) to fetch via nba_api V3.", len(new_games))

    new_meta_list: list[pd.DataFrame] = []
    new_tb_list: list[pd.DataFrame] = []
    new_pb_list: list[pd.DataFrame] = []
    new_q4_list: list[pd.DataFrame] = []

    for g in new_games:
        gid = g["nba_game_id"]
        logger.info("Fetching V3 box scores & PBP for %s (nba_game_id=%s)", g["game_key"], gid)
        summary = client.fetch_boxscore_summary_v3(gid)
        trad = client.fetch_boxscore_traditional_v3(gid)
        pbp = client.fetch_play_by_play_v3(gid)

        meta_df, tb_df, pb_df, q4_df = normalize_nba_api_game(g, summary, trad, pbp)
        if len(tb_df) != 2:
            logger.warning("Skipping %s: expected 2 team_box rows, got %d", g["game_key"], len(tb_df))
            continue
        new_meta_list.append(meta_df)
        new_tb_list.append(tb_df)
        new_pb_list.append(pb_df)
        new_q4_list.append(q4_df)

    if not new_meta_list:
        logger.info("No complete new games could be normalized.")
        return 0

    new_meta = pd.concat(new_meta_list, ignore_index=True)
    new_tb = pd.concat(new_tb_list, ignore_index=True)
    new_pb = pd.concat(new_pb_list, ignore_index=True)
    new_q4 = pd.concat(new_q4_list, ignore_index=True)

    new_gm = build_games_master(new_meta, new_tb, new_pb, new_q4)

    combined_gm = pd.concat([gm_existing, new_gm], ignore_index=True).drop_duplicates(
        subset=["game_key"], keep="last"
    )
    combined_tb = pd.concat([tb_existing, new_tb], ignore_index=True).drop_duplicates(
        subset=["game_key", "team"], keep="last"
    )
    combined_pb = pd.concat([pb_existing, new_pb], ignore_index=True).drop_duplicates(
        subset=["game_key", "team", "player_id"], keep="last"
    )

    save_core_tables(
        combined_gm,
        combined_tb,
        combined_pb,
        mirror_sqlite=True if args.sqlite else None,
    )
    logger.info("Incremental update complete: added %d game(s).", len(new_gm))
    return 0


def cmd_ingest_odds(args: argparse.Namespace) -> int:
    """Ingest local historical NBA odds CSV/Parquet file and join onto games_master."""
    ensure_directories()
    summary = ingest_historical_odds_into_master(
        odds_path=args.path,
        odds_format=args.odds_format,
        mirror_sqlite=True if args.sqlite else None,
    )
    print(
        f"Ingested odds from {args.path}: "
        f"{summary['matched_games']:,} / {summary['master_games']:,} master games matched "
        f"({summary['match_rate_pct']:.2f}%)."
    )
    return 0


def cmd_upcoming(args: argparse.Namespace) -> int:
    """Fetch upcoming NBA odds (The Odds API) and official injury report (nbainjuries)."""
    ensure_directories()
    slate = fetch_upcoming_slate(only_today_et=not args.all_dates)
    injuries = fetch_latest_injuries()
    save_upcoming_tables(
        slate,
        injuries,
        mirror_sqlite=True if args.sqlite else None,
    )
    print(
        f"Saved upcoming_slate.parquet ({len(slate)} games) and "
        f"upcoming_injuries.parquet ({len(injuries)} injury records)."
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Run automated data integrity checks and print verification report."""
    passed = run_verification(
        spot_check_count=args.spot_checks,
        seed=args.seed,
    )
    return 0 if passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="NBA Data Ingestion & Ground-Truth Label Pipeline",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    # backfill
    p_back = sub.add_parser("backfill", help="Backfill historical seasons from SportsDataverse")
    p_back.add_argument("--start-season", default=DEFAULT_START_SEASON, help="e.g. 2021-22")
    p_back.add_argument("--end-season", default=DEFAULT_END_SEASON, help="e.g. 2026-27")
    p_back.add_argument("--force", action="store_true", help="Re-download cached raw files")
    p_back.add_argument(
        "--skip-nba-ids",
        action="store_true",
        help="Skip LeagueGameFinder lookup for official 10-digit nba_game_id",
    )
    p_back.add_argument("--sqlite", action="store_true", help="Also mirror tables to SQLite")
    p_back.set_defaults(func=cmd_backfill)

    # update
    p_upd = sub.add_parser("update", help="Incrementally pull newly completed games via nba_api V3")
    p_upd.add_argument("--since", default=None, help="Override start date (YYYY-MM-DD in ET)")
    p_upd.add_argument("--sqlite", action="store_true", help="Also mirror tables to SQLite")
    p_upd.set_defaults(func=cmd_update)

    # ingest-odds
    p_odds = sub.add_parser("ingest-odds", help="Ingest local historical odds CSV/Parquet")
    p_odds.add_argument("--path", required=True, help="Path to CSV or Parquet odds file")
    p_odds.add_argument(
        "--odds-format",
        choices=("auto", "american", "decimal"),
        default="auto",
        help="Moneyline odds format (default: auto-detect)",
    )
    p_odds.add_argument("--sqlite", action="store_true", help="Also mirror tables to SQLite")
    p_odds.set_defaults(func=cmd_ingest_odds)

    # upcoming
    p_upc = sub.add_parser("upcoming", help="Fetch today's upcoming odds and NBA injury report")
    p_upc.add_argument(
        "--all-dates",
        action="store_true",
        help="Include all returned upcoming dates instead of filtering to today (ET)",
    )
    p_upc.add_argument("--sqlite", action="store_true", help="Also mirror tables to SQLite")
    p_upc.set_defaults(func=cmd_upcoming)

    # verify
    p_ver = sub.add_parser("verify", help="Run automated data integrity checks")
    p_ver.add_argument("--spot-checks", type=int, default=3, help="Number of random games to spot-check")
    p_ver.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible spot-checks")
    p_ver.set_defaults(func=cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
