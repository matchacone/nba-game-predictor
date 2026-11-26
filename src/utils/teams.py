"""Centralized 30-team NBA canonical code lookup and normalization.

Every external source (SportsDataverse/ESPN, nba_api, Kaggle odds, The Odds API,
nbainjuries) MUST normalize team identifiers through this module.
"""

from __future__ import annotations

import re

OFFICIAL_NBA_TEAMS: frozenset[str] = frozenset(
    {
        "ATL",
        "BOS",
        "BKN",
        "CHA",
        "CHI",
        "CLE",
        "DAL",
        "DEN",
        "DET",
        "GSW",
        "HOU",
        "IND",
        "LAC",
        "LAL",
        "MEM",
        "MIA",
        "MIL",
        "MIN",
        "NOP",
        "NYK",
        "OKC",
        "ORL",
        "PHI",
        "PHX",
        "POR",
        "SAC",
        "SAS",
        "TOR",
        "UTA",
        "WAS",
    }
)

# Canonical 30-team dictionary: official NBA 3-letter code -> known aliases across
# ESPN / SportsDataverse, Basketball-Reference, The Odds API, Kaggle, and NBA.com.
TEAM_ALIASES: dict[str, tuple[str, ...]] = {
    "ATL": ("ATL", "Atlanta Hawks", "Atlanta", "Hawks"),
    "BOS": ("BOS", "Boston Celtics", "Boston", "Celtics"),
    "BKN": ("BKN", "BRK", "NJN", "Brooklyn Nets", "Brooklyn", "Nets", "New Jersey Nets"),
    "CHA": ("CHA", "CHO", "CHH", "Charlotte Hornets", "Charlotte", "Hornets", "Charlotte Bobcats"),
    "CHI": ("CHI", "Chicago Bulls", "Chicago", "Bulls"),
    "CLE": ("CLE", "Cleveland Cavaliers", "Cleveland", "Cavaliers", "Cavs"),
    "DAL": ("DAL", "Dallas Mavericks", "Dallas", "Mavericks", "Mavs"),
    "DEN": ("DEN", "Denver Nuggets", "Denver", "Nuggets"),
    "DET": ("DET", "Detroit Pistons", "Detroit", "Pistons"),
    "GSW": ("GSW", "GS", "Golden State Warriors", "Golden State", "Warriors"),
    "HOU": ("HOU", "Houston Rockets", "Houston", "Rockets"),
    "IND": ("IND", "Indiana Pacers", "Indiana", "Pacers"),
    "LAC": ("LAC", "LA Clippers", "Los Angeles Clippers", "L.A. Clippers", "Clippers"),
    "LAL": ("LAL", "LA Lakers", "Los Angeles Lakers", "L.A. Lakers", "Lakers"),
    "MEM": ("MEM", "Memphis Grizzlies", "Memphis", "Grizzlies"),
    "MIA": ("MIA", "Miami Heat", "Miami", "Heat"),
    "MIL": ("MIL", "Milwaukee Bucks", "Milwaukee", "Bucks"),
    "MIN": ("MIN", "Minnesota Timberwolves", "Minnesota", "Timberwolves", "Wolves"),
    "NOP": ("NOP", "NO", "NOH", "NOK", "New Orleans Pelicans", "New Orleans", "Pelicans"),
    "NYK": ("NYK", "NY", "New York Knicks", "New York", "Knicks"),
    "OKC": ("OKC", "Oklahoma City Thunder", "Oklahoma City", "Thunder"),
    "ORL": ("ORL", "Orlando Magic", "Orlando", "Magic"),
    "PHI": ("PHI", "Philadelphia 76ers", "Philadelphia", "76ers", "Sixers", "Phila"),
    "PHX": ("PHX", "PHO", "Phoenix Suns", "Phoenix", "Suns"),
    "POR": ("POR", "Portland Trail Blazers", "Portland", "Trail Blazers", "Blazers"),
    "SAC": ("SAC", "Sacramento Kings", "Sacramento", "Kings"),
    "SAS": ("SAS", "SA", "San Antonio Spurs", "San Antonio", "Spurs"),
    "TOR": ("TOR", "Toronto Raptors", "Toronto", "Raptors"),
    "UTA": ("UTA", "UTAH", "Utah Jazz", "Utah", "Jazz"),
    "WAS": ("WAS", "WSH", "Washington Wizards", "Washington", "Wizards"),
}


def _clean_key(raw: str) -> str:
    """Normalize whitespace, punctuation, and case for lookup."""
    s = raw.strip().lower()
    s = re.sub(r"[.\-']", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


# Precomputed flat lookup map: cleaned alias -> official 3-letter NBA code
TEAM_LOOKUP: dict[str, str] = {}
for _code, _aliases in TEAM_ALIASES.items():
    TEAM_LOOKUP[_clean_key(_code)] = _code
    for _alias in _aliases:
        TEAM_LOOKUP[_clean_key(_alias)] = _code


def normalize_team_code(raw: str | None) -> str | None:
    """Map any team name or abbreviation to its official 3-letter NBA code.

    Returns None if the value cannot be mapped to one of the 30 official NBA teams
    (e.g., All-Star teams like CHK/SHQ/LEB/GIA or international exhibition opponents).
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"nan", "none", "null"}:
        return None
    return TEAM_LOOKUP.get(_clean_key(s))


def require_team_code(raw: str | None) -> str:
    """Like normalize_team_code, but raises ValueError if unmapped."""
    code = normalize_team_code(raw)
    if code is None:
        raise ValueError(f"Unrecognized NBA team identifier: {raw!r}")
    return code
