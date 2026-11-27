"""Upcoming-game Q1–Q10 inference using each team's latest N games and saved model bundle."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    GAMES_MASTER_PATH,
    MODELS_DIR,
    PLAYER_BOX_PATH,
    PREDICTIONS_DIR,
    TEAM_BOX_PATH,
    UPCOMING_INJURIES_PATH,
    UPCOMING_SLATE_PATH,
)
from src.features.last10 import build_matchup_last10_features
from src.models.train import load_model_bundle
from src.transform.team_recent import build_team_game_logs
from src.utils.teams import require_team_code
from src.utils.time_utils import make_game_key, now_et, season_str_from_date_et, to_game_date_et

logger = logging.getLogger(__name__)


def parse_matchups_arg(matchups_str: str, game_date_et: str | None = None) -> pd.DataFrame:
    """Parse CLI matchup spec like 'LAL@BOS,OKC@DEN' into a canonical matchups DataFrame."""
    gdate = to_game_date_et(game_date_et) if game_date_et else now_et().strftime("%Y-%m-%d")
    season = season_str_from_date_et(gdate)

    rows: list[dict[str, Any]] = []
    for raw_item in matchups_str.split(","):
        token = raw_item.strip()
        if not token:
            continue
        if "@" not in token:
            raise ValueError(
                f"Invalid matchup {token!r}. Expected 'AWAY@HOME' format (e.g. 'LAL@BOS')."
            )
        away_raw, home_raw = token.split("@", 1)
        away = require_team_code(away_raw)
        home = require_team_code(home_raw)
        rows.append(
            {
                "game_key": make_game_key(gdate, home, away),
                "game_date_et": gdate,
                "season": season,
                "season_type": "regular",
                "home_team": home,
                "away_team": away,
            }
        )
    if not rows:
        raise ValueError("No valid matchups provided.")
    return pd.DataFrame(rows)


def blend_log_odds(
    p_model: np.ndarray | float,
    p_market: np.ndarray | float,
    market_weight: float,
) -> np.ndarray:
    """Blend model and market probabilities cleanly in log-odds (logit) space.

    - market_weight == 0.0 -> returns p_model unchanged
    - market_weight == 1.0 -> returns p_market unchanged
    - NaN entries in p_market fall back gracefully to p_model
    """
    if not (0.0 <= market_weight <= 1.0):
        raise ValueError(f"market_weight must be in [0.0, 1.0], got {market_weight}")

    pm = np.clip(np.asarray(p_model, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pk = np.asarray(p_market, dtype=np.float64)
    if market_weight == 0.0:
        return pm

    valid = np.isfinite(pk)
    out = pm.copy()
    if np.any(valid):
        pk_clipped = np.clip(pk[valid], 1e-6, 1.0 - 1e-6)
        pm_valid = pm[valid]
        logit_m = np.log(pm_valid / (1.0 - pm_valid))
        logit_k = np.log(pk_clipped / (1.0 - pk_clipped))
        blended_logit = (1.0 - market_weight) * logit_m + market_weight * logit_k
        out[valid] = 1.0 / (1.0 + np.exp(-blended_logit))
    return out


def load_injury_alerts(
    matchup_teams: set[str],
    injuries_path: Path = UPCOMING_INJURIES_PATH,
) -> pd.DataFrame:
    """Load notable (Out / Doubtful / Questionable) injury records for teams on the slate."""
    if not injuries_path.exists():
        return pd.DataFrame()
    inj = pd.read_parquet(injuries_path)
    if inj.empty:
        return inj
    notable = inj[
        inj["team"].isin(matchup_teams)
        & inj["status"].isin(["Out", "Doubtful", "Questionable"])
    ].copy()
    return notable.sort_values(["team", "status", "player_name"]).reset_index(drop=True)


def predict_upcoming(
    *,
    model_dir: Path = MODELS_DIR / "latest",
    matchups_df: pd.DataFrame | None = None,
    slate_path: Path = UPCOMING_SLATE_PATH,
    injuries_path: Path = UPCOMING_INJURIES_PATH,
    master_path: Path = GAMES_MASTER_PATH,
    team_box_path: Path = TEAM_BOX_PATH,
    player_box_path: Path = PLAYER_BOX_PATH,
    output_dir: Path = PREDICTIONS_DIR,
    market_weight: float = 0.0,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Path]]:
    """Run Q1–Q10 predictions for upcoming NBA matchups using each team's latest N games."""
    pipeline, manifest = load_model_bundle(model_dir)
    window = int(manifest["window"])
    expected_features = list(manifest["feature_columns"])

    if matchups_df is None:
        if not slate_path.exists():
            raise FileNotFoundError(
                f"{slate_path} not found. Run `python cli.py upcoming` first or pass `--matchups LAL@BOS`."
            )
        matchups = pd.read_parquet(slate_path)
        if matchups.empty:
            raise ValueError(f"{slate_path} is empty. Pass `--matchups LAL@BOS` to predict manually.")
    else:
        matchups = matchups_df.copy()

    for p in (master_path, team_box_path, player_box_path):
        if not p.exists():
            raise FileNotFoundError(f"Required processed table missing: {p}")

    gm = pd.read_parquet(master_path)
    tb = pd.read_parquet(team_box_path)
    pb = pd.read_parquet(player_box_path)
    team_logs = build_team_game_logs(gm, tb, pb)

    feat_df = build_matchup_last10_features(matchups, team_logs, window=window)

    # Validate exact feature schema & non-empty history
    missing_cols = [c for c in expected_features if c not in feat_df.columns]
    if missing_cols:
        raise ValueError(f"Feature schema mismatch with manifest.json: missing {missing_cols[:5]}")

    zero_hist = feat_df[(feat_df["h_games_in_window"] == 0) | (feat_df["a_games_in_window"] == 0)]
    if not zero_hist.empty:
        bad_keys = zero_hist["game_key"].tolist()
        raise ValueError(f"Zero prior games found for team(s) in matchups: {bad_keys}")

    probs = pipeline.predict_proba(feat_df)

    out = feat_df[
        ["game_key", "game_date_et", "home_team", "away_team", "h_games_in_window", "a_games_in_window"]
    ].copy()
    for col in probs.columns:
        out[col] = probs[col].to_numpy()

    # Optional live market-odds log-odds blend for Q1 when slate provides p_fair_home
    if "p_fair_home" in matchups.columns:
        out["p_fair_home_market"] = matchups["p_fair_home"].to_numpy(dtype=np.float64)
        out["p_q1_home_win_model"] = out["p_q1_home_win"].to_numpy(dtype=np.float64)
        if market_weight > 0.0:
            out["p_q1_home_win"] = blend_log_odds(
                out["p_q1_home_win_model"],
                out["p_fair_home_market"],
                market_weight=market_weight,
            )

    teams_on_slate = set(out["home_team"]).union(set(out["away_team"]))
    injuries_df = load_injury_alerts(teams_on_slate, injuries_path=injuries_path)

    written: dict[str, Path] = {}
    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        date_tag = str(out["game_date_et"].iloc[0])
        pq_path = output_dir / f"predictions_{date_tag}.parquet"
        csv_path = output_dir / f"predictions_{date_tag}.csv"
        tmp_pq = pq_path.with_suffix(".parquet.tmp")
        out.to_parquet(tmp_pq, index=False, engine="pyarrow")
        tmp_pq.replace(pq_path)
        out.to_csv(csv_path, index=False)
        written["parquet"] = pq_path
        written["csv"] = csv_path
        logger.info("Saved %d game predictions -> %s & %s", len(out), pq_path, csv_path)

    return out, injuries_df, written
