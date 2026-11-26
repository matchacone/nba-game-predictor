"""Unit tests for odds conversion, multiplicative de-vigging, and upcoming parsing."""

import math
from pathlib import Path

import pandas as pd

from src.ingest.odds_historical import (
    devig_moneyline_pair,
    load_historical_odds_file,
    moneyline_to_implied_prob,
)
from src.ingest.upcoming import normalize_injury_status, parse_odds_api_events


def test_american_and_decimal_implied_probabilities():
    assert math.isclose(moneyline_to_implied_prob(-110), 110 / 210, rel_tol=1e-9)
    assert math.isclose(moneyline_to_implied_prob(+150), 100 / 250, rel_tol=1e-9)
    assert math.isclose(moneyline_to_implied_prob(2.0, odds_format="decimal"), 0.5, rel_tol=1e-9)
    assert math.isclose(moneyline_to_implied_prob(1.9090909, odds_format="auto"), 1 / 1.9090909, rel_tol=1e-6)


def test_multiplicative_devig():
    # Equal -110 / -110 -> exact 0.50
    assert math.isclose(devig_moneyline_pair(-110, -110), 0.5, rel_tol=1e-9)
    # Asymmetric -200 / +170
    p_h = 200 / 300
    p_a = 100 / 270
    expected = p_h / (p_h + p_a)
    assert math.isclose(devig_moneyline_pair(-200, 170), expected, rel_tol=1e-9)


def test_load_historical_odds_csv_with_whos_favored(tmp_path: Path):
    csv_path = tmp_path / "kaggle_odds.csv"
    df = pd.DataFrame(
        [
            {
                "date": "2025-06-22",
                "home": "Oklahoma City Thunder",
                "away": "Indiana Pacers",
                "whos_favored": "home",
                "spread": 7.5,
                "total": 215.5,
                "moneyline_home": -300,
                "moneyline_away": 240,
            },
            {
                "date": "2025-06-19",
                "home": "IND",
                "away": "OKC",
                "whos_favored": "away",
                "spread": 5.5,
                "total": 222.0,
                "moneyline_home": 180,
                "moneyline_away": -220,
            },
        ]
    )
    df.to_csv(csv_path, index=False)

    out = load_historical_odds_file(csv_path)
    assert len(out) == 2
    r1 = out[out["game_key"] == "2025-06-22_OKC_IND"].iloc[0]
    assert r1["spread_home_close"] == -7.5
    assert r1["total_close"] == 215.5
    assert math.isclose(r1["p_fair_home_close"], (0.75) / (0.75 + 100 / 340), rel_tol=1e-9)

    r2 = out[out["game_key"] == "2025-06-19_IND_OKC"].iloc[0]
    assert r2["spread_home_close"] == 5.5


def test_parse_odds_api_events_consensus():
    events = [
        {
            "home_team": "Boston Celtics",
            "away_team": "Los Angeles Lakers",
            "commence_time": "2026-11-27T00:30:00Z",  # 2026-11-26 19:30 ET
            "bookmakers": [
                {
                    "key": "fanduel",
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": "Boston Celtics", "price": -150},
                                {"name": "Los Angeles Lakers", "price": 130},
                            ],
                        },
                        {
                            "key": "spreads",
                            "outcomes": [
                                {"name": "Boston Celtics", "point": -3.5, "price": -110},
                                {"name": "Los Angeles Lakers", "point": 3.5, "price": -110},
                            ],
                        },
                        {
                            "key": "totals",
                            "outcomes": [
                                {"name": "Over", "point": 228.5, "price": -110},
                                {"name": "Under", "point": 228.5, "price": -110},
                            ],
                        },
                    ],
                }
            ],
        }
    ]
    slate = parse_odds_api_events(events, target_date_et="2026-11-26")
    assert len(slate) == 1
    assert slate.iloc[0]["game_key"] == "2026-11-26_BOS_LAL"
    assert slate.iloc[0]["spread_home"] == -3.5
    assert slate.iloc[0]["total"] == 228.5
    assert 0.55 < slate.iloc[0]["p_fair_home"] < 0.60


def test_injury_status_normalization():
    assert normalize_injury_status("Available") == "Active"
    assert normalize_injury_status("Probable") == "Active"
    assert normalize_injury_status("Questionable") == "Questionable"
    assert normalize_injury_status("Doubtful") == "Doubtful"
    assert normalize_injury_status("Out") == "Out"
