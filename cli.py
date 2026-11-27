"""Command-line interface for the NBA Data Ingestion & Label Pipeline.

Subcommands:
  backfill        --start-season 2021-22 --end-season 2026-27 [--force] [--skip-nba-ids] [--sqlite]
  update          [--since YYYY-MM-DD] [--sqlite]
  ingest-odds     --path data/raw/odds/<file.csv> [--odds-format auto|american|decimal] [--sqlite]
  upcoming        [--all-dates] [--sqlite]
  verify          [--spot-checks 3] [--seed 42]
  team-recent     [--n 10] [--season YYYY-YY] [--team BOS,LAL] [--no-csv]
  build-features  [--window 10] [--output PATH]
  backtest        [--window 10] [--no-holdout]
  train           [--window 10] [--cutoff YYYY-MM-DD]
  predict         [--date YYYY-MM-DD] [--matchups LAL@BOS,OKC@DEN] [--market-weight 0.0]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import pandas as pd

from config import (
    DEFAULT_END_SEASON,
    DEFAULT_RECENT_WINDOW,
    DEFAULT_START_SEASON,
    FEATURES_LAST10_PATH,
    GAMES_MASTER_PATH,
    MODELS_DIR,
    PLAYER_BOX_PATH,
    PROCESSED_DIR,
    TEAM_BOX_PATH,
    ensure_directories,
)
from src.features.last10 import FEATURE_COLUMNS, export_last10_features
from src.models.predict import parse_matchups_arg, predict_upcoming
from src.models.train import run_backtest, train_and_save
from src.ingest.nba_api_client import NBAApiV3Client
from src.ingest.odds_historical import ingest_historical_odds_into_master
from src.ingest.sdv import load_sdv_season
from src.ingest.upcoming import fetch_latest_injuries, fetch_upcoming_slate
from src.transform.labels import build_games_master
from src.transform.normalize import normalize_nba_api_game, normalize_sdv_season
from src.transform.team_recent import export_team_recent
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


def cmd_team_recent(args: argparse.Namespace) -> int:
    """Extract last N games per team with team-perspective Q1–Q10 stats & rates."""
    ensure_directories()
    teams_filter = [t.strip() for t in args.team.split(",")] if args.team else None
    games_df, summary_df, written = export_team_recent(
        n_games=args.n,
        season=args.season,
        teams=teams_filter,
        export_csv=not args.no_csv,
    )

    display_cols = [
        "team",
        "games",
        "wins",
        "avg_margin",
        "q1_win_pct",
        "q2_2plus_dd_pct",
        "q3_bench_more_pct",
        "q4_more_tov_pct",
        "q5_more_pf_pct",
        "q6_both_lead_q4_pct",
        "q7_both_q1_25_pct",
        "q8_any_30plus_pct",
        "q9_any_5plus_3pm_pct",
        "q10_loser_25plus_pct",
    ]
    short_headers = {
        "team": "TEAM",
        "games": "GP",
        "wins": "W",
        "avg_margin": "MRG",
        "q1_win_pct": "Q1_W%",
        "q2_2plus_dd_pct": "Q2_DD%",
        "q3_bench_more_pct": "Q3_BN%",
        "q4_more_tov_pct": "Q4_TO%",
        "q5_more_pf_pct": "Q5_PF%",
        "q6_both_lead_q4_pct": "Q6_Q4%",
        "q7_both_q1_25_pct": "Q7_Q1%",
        "q8_any_30plus_pct": "Q8_30%",
        "q9_any_5plus_3pm_pct": "Q9_3M%",
        "q10_loser_25plus_pct": "Q10_L%",
    }
    print(f"\nLAST {args.n} GAMES PER TEAM — Q1–Q10 SUMMARY ({len(summary_df)} teams, {len(games_df)} team-games)")
    print(summary_df[display_cols].rename(columns=short_headers).to_string(index=False))
    print("\nSaved files:")
    for label, path in written.items():
        print(f"  - {label}: {path}")
    return 0


def cmd_build_features(args: argparse.Namespace) -> int:
    """Build leak-free rolling last-N matchup feature dataset for Q1–Q10 modeling."""
    ensure_directories()
    features_df, out_path = export_last10_features(
        window=args.window,
        output_path=args.output,
    )
    full_mask = features_df["has_full_window"]
    full_nulls = int(features_df.loc[full_mask, FEATURE_COLUMNS].isna().sum().sum())
    print(
        f"Built rolling last-{args.window} feature matrix -> {out_path}\n"
        f"  Total games        : {len(features_df):,}\n"
        f"  Full-window games  : {int(full_mask.sum()):,} "
        f"({100.0 * full_mask.mean():.1f}%)\n"
        f"  Feature columns    : {len(FEATURE_COLUMNS)}\n"
        f"  Full-window NaNs   : {full_nulls}"
    )
    return 0


def _features_path_for_window(window: int) -> Path:
    return (
        FEATURES_LAST10_PATH
        if window == DEFAULT_RECENT_WINDOW
        else PROCESSED_DIR / f"features_last{window}.parquet"
    )


def cmd_backtest(args: argparse.Namespace) -> int:
    """Run expanding-window seasonal CV + optional holdout evaluation for Q1–Q10."""
    ensure_directories()
    feat_path = Path(args.features) if args.features else _features_path_for_window(args.window)
    result = run_backtest(
        features_path=feat_path,
        include_holdout=not args.no_holdout,
    )
    cols = ["target", "n_games", "base_brier", "brier", "brier_skill_pct", "log_loss", "roc_auc", "ece"]
    if not result["cv_summary"].empty:
        print("\nEXPANDING-WINDOW CV SUMMARY (2023-24, 2024-25, 2025-26)")
        print(result["cv_summary"][cols].round(4).to_string(index=False))
    if not result["holdout_summary"].empty:
        print("\nLIVE HOLDOUT SUMMARY (2026-27)")
        print(result["holdout_summary"][cols].round(4).to_string(index=False))
    print(f"\nSaved report -> {result['report_path']}")
    print(f"Saved OOF    -> {result['oof_path']}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Train final Q1–Q10 models on all completed games and persist to models/latest/."""
    ensure_directories()
    feat_path = Path(args.features) if args.features else _features_path_for_window(args.window)
    _, manifest, latest_dir = train_and_save(
        features_path=feat_path,
        window=args.window,
        cutoff_date=args.cutoff,
    )
    print(
        f"Trained Q1–Q10 model bundle -> {latest_dir}\n"
        f"  Model class   : {manifest['model_class']}\n"
        f"  Window        : last {manifest['window']} games\n"
        f"  Train games   : {manifest['n_train_games']:,} "
        f"({manifest['min_game_date_et']} .. {manifest['max_game_date_et']})"
    )
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """Predict Q1–Q10 probabilities for upcoming matchups using each team's latest N games."""
    ensure_directories()
    matchups_df = (
        parse_matchups_arg(args.matchups, game_date_et=args.date)
        if args.matchups
        else None
    )
    model_dir = Path(args.model_dir) if args.model_dir else MODELS_DIR / "latest"
    preds_df, injuries_df, written = predict_upcoming(
        model_dir=model_dir,
        matchups_df=matchups_df,
        market_weight=args.market_weight,
    )

    short_headers = {
        "game_key": "GAME",
        "p_q1_home_win": "Q1_HmW",
        "p_q2_two_plus_dd": "Q2_DD",
        "p_q3_home_bench_more": "Q3_Bn",
        "p_q4_home_more_tov": "Q4_TO",
        "p_q5_home_more_pf": "Q5_PF",
        "p_q6_both_lead_q4": "Q6_Q4",
        "p_q7_both_q1_25plus": "Q7_Q1",
        "p_q8_any_30plus": "Q8_30+",
        "p_q9_any_5plus_3pm": "Q9_3M",
        "p_q10_loser_25plus": "Q10_L25",
    }
    show_cols = [c for c in short_headers if c in preds_df.columns]
    display = preds_df[show_cols].copy()
    for c in show_cols:
        if c != "game_key":
            display[c] = (display[c] * 100.0).round(1)
    print("\nQ1–Q10 PREDICTED PROBABILITIES (%)")
    print(display.rename(columns=short_headers).to_string(index=False))

    if not injuries_df.empty:
        print(f"\nINJURY ALERTS ({len(injuries_df)} Out/Doubtful/Questionable players on slate):")
        print(injuries_df[["team", "player_name", "status", "reason"]].to_string(index=False))

    if written:
        print("\nSaved predictions:")
        for label, path in written.items():
            print(f"  - {label}: {path}")
    return 0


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

    # team-recent
    p_rec = sub.add_parser(
        "team-recent",
        help="Extract last N games per team (team-perspective Q1–Q10 game logs & summary)",
    )
    p_rec.add_argument(
        "--n",
        type=int,
        default=DEFAULT_RECENT_WINDOW,
        help=f"Number of most recent games per team (default: {DEFAULT_RECENT_WINDOW})",
    )
    p_rec.add_argument("--season", default=None, help="Optional season filter (e.g. 2026-27)")
    p_rec.add_argument("--team", default=None, help="Optional comma-separated team codes (e.g. BOS,LAL)")
    p_rec.add_argument("--no-csv", action="store_true", help="Write Parquet only (skip CSV export)")
    p_rec.set_defaults(func=cmd_team_recent)

    # build-features
    p_feat = sub.add_parser(
        "build-features",
        help="Build leak-free rolling last-N matchup feature Parquet for Q1–Q10 modeling",
    )
    p_feat.add_argument(
        "--window",
        type=int,
        default=DEFAULT_RECENT_WINDOW,
        help=f"Rolling prior-games window size per team (default: {DEFAULT_RECENT_WINDOW})",
    )
    p_feat.add_argument(
        "--output",
        default=None,
        help="Optional custom output Parquet path (defaults to data/processed/features_last{window}.parquet)",
    )
    p_feat.set_defaults(func=cmd_build_features)

    # backtest
    p_bt = sub.add_parser("backtest", help="Run expanding-window seasonal CV backtest for Q1–Q10")
    p_bt.add_argument(
        "--window",
        type=int,
        default=DEFAULT_RECENT_WINDOW,
        help=f"Feature window size (default: {DEFAULT_RECENT_WINDOW})",
    )
    p_bt.add_argument("--features", default=None, help="Optional custom features Parquet path")
    p_bt.add_argument("--no-holdout", action="store_true", help="Skip 2026-27 live holdout fold")
    p_bt.set_defaults(func=cmd_backtest)

    # train
    p_tr = sub.add_parser("train", help="Train final Q1–Q10 models and save to models/latest/")
    p_tr.add_argument(
        "--window",
        type=int,
        default=DEFAULT_RECENT_WINDOW,
        help=f"Feature window size (default: {DEFAULT_RECENT_WINDOW})",
    )
    p_tr.add_argument("--features", default=None, help="Optional custom features Parquet path")
    p_tr.add_argument("--cutoff", default=None, help="Optional max game_date_et (YYYY-MM-DD)")
    p_tr.set_defaults(func=cmd_train)

    # predict
    p_pr = sub.add_parser("predict", help="Predict Q1–Q10 probabilities for upcoming matchups")
    p_pr.add_argument(
        "--matchups",
        default=None,
        help="Manual comma-separated matchups in AWAY@HOME format (e.g. 'LAL@BOS,OKC@DEN')",
    )
    p_pr.add_argument("--date", default=None, help="Game date in ET (YYYY-MM-DD, default: today ET)")
    p_pr.add_argument(
        "--market-weight",
        type=float,
        default=0.0,
        help="Optional log-odds weight [0..1] for live market p_fair_home on Q1 (default: 0.0)",
    )
    p_pr.add_argument("--model-dir", default=None, help="Optional saved model directory (default: models/latest)")
    p_pr.set_defaults(func=cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
