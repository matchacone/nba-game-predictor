"""Central configuration for the NBA Data Ingestion & Label Pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Base paths
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
PREDICTIONS_DIR = PROCESSED_DIR / "predictions"

SDV_RAW_DIR = RAW_DIR / "sdv"
NBA_API_RAW_DIR = RAW_DIR / "nba_api"
ODDS_RAW_DIR = RAW_DIR / "odds"
UPCOMING_RAW_DIR = RAW_DIR / "upcoming"

# Output Parquet paths
GAMES_MASTER_PATH = PROCESSED_DIR / "games_master.parquet"
TEAM_BOX_PATH = PROCESSED_DIR / "team_box.parquet"
PLAYER_BOX_PATH = PROCESSED_DIR / "player_box.parquet"
FEATURES_LAST10_PATH = PROCESSED_DIR / "features_last10.parquet"
UPCOMING_SLATE_PATH = PROCESSED_DIR / "upcoming_slate.parquet"
UPCOMING_INJURIES_PATH = PROCESSED_DIR / "upcoming_injuries.parquet"
SQLITE_DB_PATH = PROCESSED_DIR / "nba_pipeline.sqlite"

# Rolling feature window default
DEFAULT_RECENT_WINDOW = 10

# Optional SQLite mirror
ENABLE_SQLITE_MIRROR = os.getenv("ENABLE_SQLITE_MIRROR", "0").strip().lower() in {
    "1",
    "true",
    "yes",
}

# Timezone
EASTERN_TZ = "America/New_York"

# Default season range
DEFAULT_START_SEASON = "2021-22"
DEFAULT_END_SEASON = "2026-27"

# SportsDataverse GitHub releases configuration
SDV_BASE_URL = "https://github.com/sportsdataverse/sportsdataverse-data/releases/download"
SDV_RELEASES = {
    "schedule": ("espn_nba_schedules", "nba_schedule_{year}.parquet"),
    "team_box": ("espn_nba_team_boxscores", "team_box_{year}.parquet"),
    "player_box": ("espn_nba_player_boxscores", "player_box_{year}.parquet"),
    "pbp": ("espn_nba_pbp", "play_by_play_{year}.parquet"),
}

# Polite rate limiting & retry settings for nba_api and HTTP calls
NBA_API_DELAY_MIN_SEC = 0.8
NBA_API_DELAY_MAX_SEC = 1.2
HTTP_MAX_RETRIES = 4
HTTP_BACKOFF_BASE_SEC = 1.5
HTTP_TIMEOUT_SEC = 60

# The Odds API settings
THE_ODDS_API_KEY = os.getenv("THE_ODDS_API_KEY", "").strip()
THE_ODDS_API_BASE_URL = "https://api.the-odds-api.com/v4"
THE_ODDS_API_SPORT = "basketball_nba"
THE_ODDS_API_REGIONS = "us"
THE_ODDS_API_MARKETS = "h2h,spreads,totals"
THE_ODDS_API_ODDS_FORMAT = "american"

# Flexible column mapping for historical Kaggle NBA odds CSV/Parquet files.
# Each canonical field maps to a prioritized list of candidate column names (case-insensitive).
ODDS_COLUMN_CANDIDATES: dict[str, list[str]] = {
    "game_date": [
        "game_date_et",
        "game_date",
        "date",
        "gamedate",
        "game_datetime",
        "commence_time",
    ],
    "home_team": [
        "home_team",
        "home",
        "team_home",
        "home_abbr",
        "home_abbreviation",
        "home_team_abbr",
        "h_team",
    ],
    "away_team": [
        "away_team",
        "away",
        "visitor",
        "visitor_team",
        "team_away",
        "away_abbr",
        "away_abbreviation",
        "away_team_abbr",
        "a_team",
    ],
    "home_ml_open": [
        "home_ml_open",
        "ml_home_open",
        "moneyline_home_open",
        "open_ml_home",
        "home_open_ml",
        "home_moneyline_open",
    ],
    "away_ml_open": [
        "away_ml_open",
        "ml_away_open",
        "moneyline_away_open",
        "open_ml_away",
        "away_open_ml",
        "away_moneyline_open",
    ],
    "home_ml_close": [
        "home_ml_close",
        "ml_home_close",
        "moneyline_home_close",
        "close_ml_home",
        "home_close_ml",
        "home_moneyline_close",
        "moneyline_home",
        "home_moneyline",
        "ml_home",
        "home_ml",
        "home_odds",
        "odds_home",
    ],
    "away_ml_close": [
        "away_ml_close",
        "ml_away_close",
        "moneyline_away_close",
        "close_ml_away",
        "away_close_ml",
        "away_moneyline_close",
        "moneyline_away",
        "away_moneyline",
        "ml_away",
        "away_ml",
        "away_odds",
        "odds_away",
    ],
    "spread_home_close": [
        "spread_home_close",
        "home_spread_close",
        "spread_home",
        "home_spread",
        "spread",
        "spread_close",
        "close_spread",
        "home_line",
    ],
    "total_close": [
        "total_close",
        "close_total",
        "total",
        "over_under",
        "ou_close",
        "ou",
        "total_points",
    ],
    # Optional alternative Kaggle schema: favorite/whos_favored + spread
    "whos_favored": [
        "whos_favored",
        "favorite",
        "favored",
    ],
}

# All 10 binary target label column names in canonical order
TARGET_LABEL_COLUMNS = [
    "y_q1_home_win",
    "y_q2_two_plus_dd",
    "y_q3_home_bench_more",
    "y_q4_home_more_tov",
    "y_q5_home_more_pf",
    "y_q6_both_lead_q4",
    "y_q7_both_q1_25plus",
    "y_q8_any_30plus",
    "y_q9_any_5plus_3pm",
    "y_q10_loser_25plus",
]


def ensure_directories() -> None:
    """Create required data and model directories if they do not exist."""
    for d in (
        SDV_RAW_DIR,
        NBA_API_RAW_DIR,
        ODDS_RAW_DIR,
        UPCOMING_RAW_DIR,
        PROCESSED_DIR,
        MODELS_DIR,
        PREDICTIONS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)
