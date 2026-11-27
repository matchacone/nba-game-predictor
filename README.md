# NBA Game Predictor (Q1–Q10)

End-to-end NBA data ingestion, ground-truth label generation, leak-free rolling last-10 feature engineering, expanding-window backtesting, and upcoming-game probability prediction for 10 binary game targets (`Q1`–`Q10`).

## Setup

```bash
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env   # optional: add THE_ODDS_API_KEY for `cli.py upcoming`
```

## Your Modeling File

Implement `TargetLogRegModel` in `src/models/logreg_model.py`, then verify with:

```bash
.venv/bin/pytest tests/test_logreg_model.py -v
```

Once those tests pass, the entire modeling CLI (`backtest`, `train`, `predict`) works automatically!

## CLI Commands

| Command | Purpose |
|---|---|
| `python cli.py backfill --start-season 2021-22 --end-season 2026-27` | Download SportsDataverse Parquet seasons & build core tables |
| `python cli.py update` | Pull newly completed games via `nba_api` V3 endpoints |
| `python cli.py ingest-odds --path data/raw/odds/<file.csv>` | Normalize, de-vig, and merge historical odds into `games_master` |
| `python cli.py upcoming` | Fetch today's odds (The Odds API) & official NBA injury report |
| `python cli.py verify` | Run 5 automated data integrity checks + raw PBP spot-checks |
| `python cli.py team-recent --n 10` | Export each team's last 10 games & Q1–Q10 summary (Parquet + CSV) |
| `python cli.py build-features --window 10` | Build leak-free rolling last-10 matchup dataset (`features_last10.parquet`) |
| `python cli.py backtest` | Run expanding-window seasonal CV (`2023-24..2025-26`) + `2026-27` holdout |
| `python cli.py train` | Train final Q1–Q10 bundle on all completed games -> `models/latest/` |
| `python cli.py predict --date 2026-11-27 --matchups "LAL@BOS,OKC@DEN"` | Predict Q1–Q10 probabilities from each team's latest 10 games |

## Daily Workflow

```bash
.venv/bin/python cli.py update
.venv/bin/python cli.py build-features --window 10
.venv/bin/python cli.py train
.venv/bin/python cli.py predict --date YYYY-MM-DD --matchups "AWAY@HOME,..."
```
