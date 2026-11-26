"""Unit tests for team normalization, ET timezone conversion, and canonical game keys."""

from src.utils.teams import OFFICIAL_NBA_TEAMS, normalize_team_code
from src.utils.time_utils import (
    end_year_to_season_str,
    iter_season_end_years,
    make_game_key,
    season_str_to_end_year,
    to_game_date_et,
)


def test_official_team_count():
    assert len(OFFICIAL_NBA_TEAMS) == 30


def test_espn_and_bref_and_full_names_normalize():
    cases = {
        "GS": "GSW",
        "Golden State Warriors": "GSW",
        "NO": "NOP",
        "New Orleans Pelicans": "NOP",
        "NY": "NYK",
        "New York Knicks": "NYK",
        "SA": "SAS",
        "UTAH": "UTA",
        "WSH": "WAS",
        "BRK": "BKN",
        "CHO": "CHA",
        "PHO": "PHX",
        "LA Clippers": "LAC",
        "Los Angeles Lakers": "LAL",
        "76ers": "PHI",
        "Trail Blazers": "POR",
    }
    for raw, expected in cases.items():
        assert normalize_team_code(raw) == expected


def test_non_nba_teams_return_none():
    for raw in ("CHK", "SHQ", "LEB", "GIA", "WORLD", "USA", "", None):
        assert normalize_team_code(raw) is None


def test_utc_late_night_converts_to_eastern_date():
    # 10:30 PM ET on 2025-01-15 is 03:30 UTC on 2025-01-16
    assert to_game_date_et("2025-01-16T03:30:00Z") == "2025-01-15"
    # Date-only string stays unchanged
    assert to_game_date_et("2025-01-15") == "2025-01-15"


def test_season_helpers_and_game_key():
    assert season_str_to_end_year("2021-22") == 2022
    assert end_year_to_season_str(2027) == "2026-27"
    assert iter_season_end_years("2021-22", "2026-27") == [2022, 2023, 2024, 2025, 2026, 2027]
    assert make_game_key("2025-06-22", "OKC", "IND") == "2025-06-22_OKC_IND"
