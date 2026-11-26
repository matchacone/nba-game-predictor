"""Normalize SportsDataverse and nba_api V3 raw data into canonical pipeline tables.

Handles:
  - Filtering out All-Star, preseason, exhibition, and incomplete games
  - Tagging season_type in {'regular', 'playin', 'playoffs'}
  - US Eastern Time (America/New_York) date derivation
  - Centralized 30-team NBA code normalization
  - Exact Q1..Q4 quarter score extraction and Q4 play-by-play margin transitions
  - Bench points/minutes computed consistently from player_box non-starters
"""

from __future__ import annotations

import ast
import logging
import re
from typing import Any

import numpy as np
import pandas as pd

from src.transform.labels import compute_is_double_double, compute_q4_margins_from_series
from src.utils.teams import normalize_team_code
from src.utils.time_utils import (
    end_year_to_season_str,
    make_game_key,
    season_str_from_date_et,
    series_to_game_date_et,
)

logger = logging.getLogger(__name__)

# ESPN / SportsDataverse season_type integers -> canonical tags
SDV_SEASON_TYPE_MAP: dict[int, str] = {
    2: "regular",
    3: "playoffs",
    5: "playin",
}

# ESPN type_id / type_abbreviation values to exclude (All-Star, NBA Cup Final exhibition)
EXCLUDED_SDV_TYPE_IDS: frozenset[int] = frozenset({4, 39})
EXCLUDED_SDV_TYPE_ABBREVS: frozenset[str] = frozenset({"ALLSTAR", "CC"})


def _parse_linescores(linescores: Any) -> dict[int, int]:
    """Parse SportsDataverse home_linescores/away_linescores into {period: pts}.

    SportsDataverse stores linescores either as a list/ndarray of dicts OR as a
    stringified numpy array of dicts separated by whitespace/newlines (no commas).
    """
    out: dict[int, int] = {}
    if linescores is None or (isinstance(linescores, float) and np.isnan(linescores)):
        return out

    items: list[Any]
    if isinstance(linescores, str):
        s = linescores.strip()
        if not s or s.lower() in {"nan", "none", "[]"}:
            return out
        # Normalize numpy string repr: insert commas between adjacent dicts `}\s*{`
        normalized = re.sub(r"\}\s+\{", "}, {", s)
        try:
            parsed = ast.literal_eval(normalized)
            items = list(parsed) if isinstance(parsed, (list, tuple)) else []
        except (SyntaxError, ValueError):
            # Fallback: extract individual {...} dict literals
            items = []
            for m in re.finditer(r"\{[^{}]+\}", s):
                try:
                    items.append(ast.literal_eval(m.group(0)))
                except (SyntaxError, ValueError):
                    continue
    else:
        try:
            items = list(linescores)
        except TypeError:
            return out

    for idx, item in enumerate(items, start=1):
        if isinstance(item, dict):
            period_val = item.get("period", idx)
            period = int(round(float(period_val))) if period_val is not None and not pd.isna(period_val) else idx
            val = item.get("value")
            if val is not None and not pd.isna(val):
                out[period] = int(round(float(val)))
    return out


def _parse_minutes_str(val: Any) -> float:
    """Convert nba_api V3 minutes ('38:12', 'PT38M12.00S', or float) to decimal minutes."""
    if val is None or pd.isna(val):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none"}:
        return 0.0
    if ":" in s:
        parts = s.split(":")
        try:
            return float(parts[0]) + float(parts[1]) / 60.0
        except ValueError:
            return 0.0
    if s.startswith("PT") and "M" in s:
        try:
            body = s[2:]
            mins_str, rest = body.split("M", 1)
            secs_str = rest.rstrip("S")
            return float(mins_str) + (float(secs_str) / 60.0 if secs_str else 0.0)
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _compute_possessions_est(
    fga: pd.Series | float,
    fta: pd.Series | float,
    oreb: pd.Series | float,
    tov: pd.Series | float,
) -> pd.Series | float:
    """Standard NBA team possessions estimate: FGA + 0.44 * FTA - OREB + TOV."""
    return fga + 0.44 * fta - oreb + tov


def extract_sdv_q4_margins(
    pbp: pd.DataFrame,
    valid_game_ids: set[int],
    game_id_to_key: dict[int, str],
    fallback_q3_scores: dict[int, tuple[int, int]],
    fallback_q4_scores: dict[int, tuple[int, int]],
) -> pd.DataFrame:
    """Compute exact Q4 max/min home margins from SportsDataverse play-by-play.

    Considers score entering Q4 (final score of Q3) and after every play-by-play
    event during period 4 only (strictly excluding OT periods >= 5).
    """
    sub = pbp[pbp["game_id"].isin(valid_game_ids)].copy()
    if not sub.empty:
        sort_cols = [c for c in ("game_id", "period_number", "game_play_number", "sequence_number") if c in sub.columns]
        sub = sub.sort_values(sort_cols, kind="mergesort")

    q3_end_map: dict[int, tuple[int, int]] = {}
    if not sub.empty:
        q3 = sub[sub["period_number"] == 3]
        if not q3.empty:
            q3_last = q3.groupby("game_id", sort=False).last()
            for gid, row in q3_last.iterrows():
                q3_end_map[int(gid)] = (int(row["home_score"]), int(row["away_score"]))

    q4_groups = {}
    if not sub.empty:
        q4 = sub[sub["period_number"] == 4]
        for gid, grp in q4.groupby("game_id", sort=False):
            q4_groups[int(gid)] = (
                grp["home_score"].to_numpy(dtype=np.int32),
                grp["away_score"].to_numpy(dtype=np.int32),
            )

    rows: list[dict[str, Any]] = []
    missing_pbp_count = 0
    for gid in sorted(valid_game_ids):
        gkey = game_id_to_key[gid]
        entering_h, entering_a = q3_end_map.get(gid, fallback_q3_scores.get(gid, (0, 0)))
        if gid in q4_groups:
            h_arr, a_arr = q4_groups[gid]
            max_m, min_m = compute_q4_margins_from_series(entering_h, entering_a, h_arr, a_arr)
        else:
            missing_pbp_count += 1
            # Fallback if PBP is missing for a game: use Q3 end and Q4 end linescores
            end_h, end_a = fallback_q4_scores.get(gid, (entering_h, entering_a))
            max_m, min_m = compute_q4_margins_from_series(entering_h, entering_a, [end_h], [end_a])

        rows.append(
            {
                "game_key": gkey,
                "q4_max_home_margin": max_m,
                "q4_min_home_margin": min_m,
            }
        )

    if missing_pbp_count > 0:
        logger.warning(
            "Fallback Q4 margins used for %d games without period-4 PBP rows",
            missing_pbp_count,
        )
    return pd.DataFrame(rows)


def normalize_sdv_season(
    raw_tables: dict[str, pd.DataFrame],
    end_year: int,
    nba_game_id_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Normalize one season of SportsDataverse Parquet tables.

    Returns (games_meta, team_box, player_box, q4_margins).
    """
    season_str = end_year_to_season_str(end_year)
    sched = raw_tables["schedule"].copy()
    tbox_raw = raw_tables["team_box"].copy()
    pbox_raw = raw_tables["player_box"].copy()
    pbp_raw = raw_tables["pbp"].copy()

    # 1. Filter schedule to completed regular/playin/playoff games between 30 NBA teams
    if "status_type_completed" in sched.columns:
        sched = sched[sched["status_type_completed"] == True].copy()  # noqa: E712

    sched["season_type_tag"] = sched["season_type"].map(SDV_SEASON_TYPE_MAP)
    sched = sched[sched["season_type_tag"].notna()].copy()

    if "type_id" in sched.columns:
        sched = sched[~sched["type_id"].isin(EXCLUDED_SDV_TYPE_IDS)].copy()
    if "type_abbreviation" in sched.columns:
        sched = sched[~sched["type_abbreviation"].isin(EXCLUDED_SDV_TYPE_ABBREVS)].copy()

    sched["home_team"] = sched["home_abbreviation"].map(normalize_team_code)
    sched["away_team"] = sched["away_abbreviation"].map(normalize_team_code)
    sched = sched[sched["home_team"].notna() & sched["away_team"].notna()].copy()

    # Derive canonical ET date from game_date_time (tz-aware America/New_York) when available
    if "game_date_time" in sched.columns and sched["game_date_time"].notna().any():
        sched["game_date_et"] = series_to_game_date_et(sched["game_date_time"])
    else:
        sched["game_date_et"] = series_to_game_date_et(sched["game_date"])

    sched["game_key"] = [
        make_game_key(d, h, a)
        for d, h, a in zip(sched["game_date_et"], sched["home_team"], sched["away_team"])
    ]

    # Restrict to games that actually have both team_box rows (2 rows per game)
    tb_counts = tbox_raw.groupby("game_id").size()
    valid_tb_gids = set(tb_counts[tb_counts == 2].index.astype(int))
    sched = sched[sched["game_id"].astype(int).isin(valid_tb_gids)].copy()

    # Deduplicate by game_key (prefer rows with PBP & team_box flags True)
    sort_pref = [c for c in ("PBP", "team_box", "player_box") if c in sched.columns]
    if sort_pref:
        sched = sched.sort_values(sort_pref, ascending=False)
    sched = sched.drop_duplicates(subset=["game_key"], keep="first").reset_index(drop=True)

    valid_gids = set(sched["game_id"].astype(int).tolist())
    gid_to_key = dict(zip(sched["game_id"].astype(int), sched["game_key"]))
    gid_to_date = dict(zip(sched["game_id"].astype(int), sched["game_date_et"]))
    gid_to_home = dict(zip(sched["game_id"].astype(int), sched["home_team"]))
    gid_to_away = dict(zip(sched["game_id"].astype(int), sched["away_team"]))

    # 2. Extract quarter linescores & overtime flag from schedule
    quarter_scores: dict[tuple[int, bool], dict[int, int]] = {}
    is_ot_map: dict[int, bool] = {}
    fallback_q3: dict[int, tuple[int, int]] = {}
    fallback_q4: dict[int, tuple[int, int]] = {}

    for _, row in sched.iterrows():
        gid = int(row["game_id"])
        h_ls = _parse_linescores(row.get("home_linescores"))
        a_ls = _parse_linescores(row.get("away_linescores"))
        quarter_scores[(gid, True)] = h_ls
        quarter_scores[(gid, False)] = a_ls

        status_period = row.get("status_period")
        max_period = max(
            [int(status_period) if pd.notna(status_period) else 4]
            + list(h_ls.keys())
            + list(a_ls.keys())
        )
        is_ot_map[gid] = max_period > 4

        h_q3_cum = sum(h_ls.get(q, 0) for q in (1, 2, 3))
        a_q3_cum = sum(a_ls.get(q, 0) for q in (1, 2, 3))
        fallback_q3[gid] = (h_q3_cum, a_q3_cum)
        fallback_q4[gid] = (h_q3_cum + h_ls.get(4, 0), a_q3_cum + a_ls.get(4, 0))

    # 3. Normalize player_box (1 row per active player-game)
    pb = pbox_raw[pbox_raw["game_id"].astype(int).isin(valid_gids)].copy()
    if "did_not_play" in pb.columns:
        pb = pb[pb["did_not_play"] != True].copy()  # noqa: E712

    pb["team"] = pb["team_abbreviation"].map(normalize_team_code)
    pb = pb[pb["team"].notna()].copy()

    pb["game_id_int"] = pb["game_id"].astype(int)
    pb["game_key"] = pb["game_id_int"].map(gid_to_key)
    pb["game_date_et"] = pb["game_id_int"].map(gid_to_date)
    pb["season"] = season_str
    pb["is_home"] = pb["team"] == pb["game_id_int"].map(gid_to_home)
    pb["opponent"] = np.where(
        pb["is_home"],
        pb["game_id_int"].map(gid_to_away),
        pb["game_id_int"].map(gid_to_home),
    )

    # Drop rows with all-null stats (inactive / DNP without flag)
    pb["minutes"] = pd.to_numeric(pb["minutes"], errors="coerce").fillna(0.0)
    pb["pts"] = pd.to_numeric(pb["points"], errors="coerce")
    active_mask = pb["pts"].notna() & ((pb["minutes"] > 0) | (pb["pts"] > 0))
    pb = pb[active_mask].copy()

    player_box = pd.DataFrame(
        {
            "game_key": pb["game_key"],
            "game_date_et": pb["game_date_et"],
            "season": pb["season"],
            "team": pb["team"],
            "opponent": pb["opponent"],
            "is_home": pb["is_home"].astype("bool"),
            "player_id": pb["athlete_id"].astype("int64").astype("string"),
            "player_name": pb["athlete_display_name"].astype("string"),
            "is_starter": pb["starter"].fillna(False).astype("bool"),
            "minutes": pb["minutes"].astype("float32"),
            "pts": pb["pts"].fillna(0).round().astype("int16"),
            "reb": pd.to_numeric(pb["rebounds"], errors="coerce").fillna(0).round().astype("int16"),
            "ast": pd.to_numeric(pb["assists"], errors="coerce").fillna(0).round().astype("int16"),
            "stl": pd.to_numeric(pb["steals"], errors="coerce").fillna(0).round().astype("int16"),
            "blk": pd.to_numeric(pb["blocks"], errors="coerce").fillna(0).round().astype("int16"),
            "fgm": pd.to_numeric(pb["field_goals_made"], errors="coerce").fillna(0).round().astype("int16"),
            "fga": pd.to_numeric(pb["field_goals_attempted"], errors="coerce").fillna(0).round().astype("int16"),
            "fg3m": pd.to_numeric(pb["three_point_field_goals_made"], errors="coerce").fillna(0).round().astype("int16"),
            "fg3a": pd.to_numeric(pb["three_point_field_goals_attempted"], errors="coerce").fillna(0).round().astype("int16"),
            "ftm": pd.to_numeric(pb["free_throws_made"], errors="coerce").fillna(0).round().astype("int16"),
            "fta": pd.to_numeric(pb["free_throws_attempted"], errors="coerce").fillna(0).round().astype("int16"),
            "tov": pd.to_numeric(pb["turnovers"], errors="coerce").fillna(0).round().astype("int16"),
            "pf": pd.to_numeric(pb["fouls"], errors="coerce").fillna(0).round().astype("int16"),
        }
    )
    # Deduplicate in case a player appears twice in raw data
    player_box = player_box.drop_duplicates(subset=["game_key", "team", "player_id"], keep="first")
    player_box["is_double_double"] = compute_is_double_double(player_box)

    # Bench points & bench minutes aggregated from non-starters in player_box
    bench_agg = (
        player_box[~player_box["is_starter"]]
        .groupby(["game_key", "team"], as_index=False)
        .agg(bench_pts=("pts", "sum"), bench_min=("minutes", "sum"))
    )

    # 4. Normalize team_box (exact 2 rows per game)
    tb = tbox_raw[tbox_raw["game_id"].astype(int).isin(valid_gids)].copy()
    tb["game_id_int"] = tb["game_id"].astype(int)
    tb["team"] = tb["team_abbreviation"].map(normalize_team_code)
    tb["game_key"] = tb["game_id_int"].map(gid_to_key)
    tb["game_date_et"] = tb["game_id_int"].map(gid_to_date)
    tb["is_home"] = tb["team"] == tb["game_id_int"].map(gid_to_home)
    tb["opponent"] = np.where(
        tb["is_home"],
        tb["game_id_int"].map(gid_to_away),
        tb["game_id_int"].map(gid_to_home),
    )

    # Official team turnovers = total_turnovers (player + team-credited turnovers)
    if "total_turnovers" in tb.columns:
        tov_series = pd.to_numeric(tb["total_turnovers"], errors="coerce")
        fallback_tov = pd.to_numeric(tb["turnovers"], errors="coerce").fillna(0) + pd.to_numeric(
            tb.get("team_turnovers", 0), errors="coerce"
        ).fillna(0)
        tov_series = tov_series.fillna(fallback_tov)
    else:
        tov_series = pd.to_numeric(tb["turnovers"], errors="coerce").fillna(0)

    # Personal fouls PF only (SDV `fouls` excludes technical_fouls)
    pf_series = pd.to_numeric(tb["fouls"], errors="coerce").fillna(0)

    q1_list, q2_list, q3_list, q4_list = [], [], [], []
    for gid, is_h in zip(tb["game_id_int"], tb["is_home"]):
        ls = quarter_scores.get((int(gid), bool(is_h)), {})
        q1_list.append(ls.get(1, 0))
        q2_list.append(ls.get(2, 0))
        q3_list.append(ls.get(3, 0))
        q4_list.append(ls.get(4, 0))

    fga_s = pd.to_numeric(tb["field_goals_attempted"], errors="coerce").fillna(0)
    fta_s = pd.to_numeric(tb["free_throws_attempted"], errors="coerce").fillna(0)
    oreb_s = pd.to_numeric(tb["offensive_rebounds"], errors="coerce").fillna(0)

    team_box = pd.DataFrame(
        {
            "game_key": tb["game_key"],
            "game_date_et": tb["game_date_et"],
            "season": season_str,
            "team": tb["team"],
            "opponent": tb["opponent"],
            "is_home": tb["is_home"].astype("bool"),
            "pts": pd.to_numeric(tb["team_score"], errors="coerce").fillna(0).round().astype("int16"),
            "opp_pts": pd.to_numeric(tb["opponent_team_score"], errors="coerce").fillna(0).round().astype("int16"),
            "q1_pts": pd.Series(q1_list, index=tb.index, dtype="int16"),
            "q2_pts": pd.Series(q2_list, index=tb.index, dtype="int16"),
            "q3_pts": pd.Series(q3_list, index=tb.index, dtype="int16"),
            "q4_pts": pd.Series(q4_list, index=tb.index, dtype="int16"),
            "fgm": pd.to_numeric(tb["field_goals_made"], errors="coerce").fillna(0).round().astype("int16"),
            "fga": fga_s.round().astype("int16"),
            "fg3m": pd.to_numeric(tb["three_point_field_goals_made"], errors="coerce").fillna(0).round().astype("int16"),
            "fg3a": pd.to_numeric(tb["three_point_field_goals_attempted"], errors="coerce").fillna(0).round().astype("int16"),
            "ftm": pd.to_numeric(tb["free_throws_made"], errors="coerce").fillna(0).round().astype("int16"),
            "fta": fta_s.round().astype("int16"),
            "oreb": oreb_s.round().astype("int16"),
            "dreb": pd.to_numeric(tb["defensive_rebounds"], errors="coerce").fillna(0).round().astype("int16"),
            "reb": pd.to_numeric(tb["total_rebounds"], errors="coerce").fillna(0).round().astype("int16"),
            "ast": pd.to_numeric(tb["assists"], errors="coerce").fillna(0).round().astype("int16"),
            "stl": pd.to_numeric(tb["steals"], errors="coerce").fillna(0).round().astype("int16"),
            "blk": pd.to_numeric(tb["blocks"], errors="coerce").fillna(0).round().astype("int16"),
            "tov": tov_series.round().astype("int16"),
            "pf": pf_series.round().astype("int16"),
            "possessions_est": _compute_possessions_est(fga_s, fta_s, oreb_s, tov_series).astype("float32"),
        }
    )

    team_box = team_box.merge(bench_agg, on=["game_key", "team"], how="left")
    team_box["bench_pts"] = team_box["bench_pts"].fillna(0).astype("int16")
    team_box["bench_min"] = team_box["bench_min"].fillna(0.0).astype("float32")
    team_box = team_box.drop_duplicates(subset=["game_key", "team"], keep="first")

    # 5. Q4 margins from PBP
    q4_margins = extract_sdv_q4_margins(
        pbp=pbp_raw,
        valid_game_ids=valid_gids,
        game_id_to_key=gid_to_key,
        fallback_q3_scores=fallback_q3,
        fallback_q4_scores=fallback_q4,
    )

    # 6. Build games_meta
    id_map = nba_game_id_map or {}
    games_meta = pd.DataFrame(
        {
            "game_key": sched["game_key"],
            "nba_game_id": sched["game_key"].map(lambda k: id_map.get(k, pd.NA)),
            "season": season_str,
            "season_type": sched["season_type_tag"],
            "game_date_et": sched["game_date_et"],
            "home_team": sched["home_team"],
            "away_team": sched["away_team"],
            "is_overtime": sched["game_id"].astype(int).map(is_ot_map).astype("bool"),
        }
    )

    logger.info(
        "Normalized SDV season %s: %d games, %d team_box rows, %d player_box rows",
        season_str,
        len(games_meta),
        len(team_box),
        len(player_box),
    )
    return games_meta, team_box, player_box, q4_margins


def normalize_nba_api_game(
    game_meta: dict[str, str],
    summary_data: dict[str, list[dict[str, Any]]],
    trad_data: dict[str, list[dict[str, Any]]],
    pbp_data: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Normalize one completed game fetched from nba_api V3 endpoints.

    Returns (games_meta_df, team_box_df, player_box_df, q4_margins_df).
    """
    gkey = game_meta["game_key"]
    nba_gid = game_meta["nba_game_id"]
    gdate = game_meta["game_date_et"]
    home_team = game_meta["home_team"]
    away_team = game_meta["away_team"]
    season_type = game_meta["season_type"]
    season_str = season_str_from_date_et(gdate)

    game_summary = (summary_data.get("game_summary") or [{}])[0]
    line_scores = summary_data.get("line_score") or []
    other_stats = summary_data.get("other_stats") or []
    player_stats = trad_data.get("player_stats") or []
    team_stats = trad_data.get("team_stats") or []

    period_count = int(game_summary.get("period", 4) or 4)
    is_ot = period_count > 4

    # Map line scores & other_stats by canonical team code
    ls_by_team: dict[str, dict[str, Any]] = {}
    for row in line_scores:
        tc = normalize_team_code(row.get("teamTricode"))
        if tc:
            ls_by_team[tc] = row

    other_by_team: dict[str, dict[str, Any]] = {}
    for row in other_stats:
        tc = normalize_team_code(row.get("teamTricode"))
        if tc:
            other_by_team[tc] = row

    # 1. Player box
    p_rows: list[dict[str, Any]] = []
    for r in player_stats:
        tc = normalize_team_code(r.get("teamTricode"))
        if not tc:
            continue
        mins = _parse_minutes_str(r.get("minutes"))
        pts = int(r.get("points") or 0)
        # Skip DNP players (0 minutes and 0 points)
        if mins <= 0.0 and pts == 0:
            continue
        is_h = tc == home_team
        opp = away_team if is_h else home_team
        pos = str(r.get("position") or "").strip()
        first = str(r.get("firstName") or "").strip()
        last = str(r.get("familyName") or "").strip()
        full_name = f"{first} {last}".strip() or str(r.get("nameI") or "")
        p_rows.append(
            {
                "game_key": gkey,
                "game_date_et": gdate,
                "season": season_str,
                "team": tc,
                "opponent": opp,
                "is_home": is_h,
                "player_id": str(r.get("personId", "")),
                "player_name": full_name,
                "is_starter": bool(pos),
                "minutes": float(mins),
                "pts": pts,
                "reb": int(r.get("reboundsTotal") or 0),
                "ast": int(r.get("assists") or 0),
                "stl": int(r.get("steals") or 0),
                "blk": int(r.get("blocks") or 0),
                "fgm": int(r.get("fieldGoalsMade") or 0),
                "fga": int(r.get("fieldGoalsAttempted") or 0),
                "fg3m": int(r.get("threePointersMade") or 0),
                "fg3a": int(r.get("threePointersAttempted") or 0),
                "ftm": int(r.get("freeThrowsMade") or 0),
                "fta": int(r.get("freeThrowsAttempted") or 0),
                "tov": int(r.get("turnovers") or 0),
                "pf": int(r.get("foulsPersonal") or 0),
            }
        )

    player_box = pd.DataFrame(p_rows)
    if not player_box.empty:
        player_box["is_double_double"] = compute_is_double_double(player_box)
        bench_map = (
            player_box[~player_box["is_starter"]]
            .groupby("team")
            .agg(bench_pts=("pts", "sum"), bench_min=("minutes", "sum"))
            .to_dict(orient="index")
        )
    else:
        bench_map = {}

    # 2. Team box (2 rows)
    pts_by_team: dict[str, int] = {}
    for r in team_stats:
        tc = normalize_team_code(r.get("teamTricode"))
        if tc:
            pts_by_team[tc] = int(r.get("points") or 0)

    t_rows: list[dict[str, Any]] = []
    for r in team_stats:
        tc = normalize_team_code(r.get("teamTricode"))
        if not tc:
            continue
        is_h = tc == home_team
        opp = away_team if is_h else home_team
        ls = ls_by_team.get(tc, {})
        oth = other_by_team.get(tc, {})
        # Prefer BoxScoreSummaryV3 other_stats.turnoversTotal (includes team turnovers)
        tov_total = oth.get("turnoversTotal")
        if tov_total is None or pd.isna(tov_total):
            tov_total = r.get("turnovers") or 0
        tov_val = int(tov_total)
        fga_val = int(r.get("fieldGoalsAttempted") or 0)
        fta_val = int(r.get("freeThrowsAttempted") or 0)
        oreb_val = int(r.get("reboundsOffensive") or 0)
        binfo = bench_map.get(tc, {"bench_pts": 0, "bench_min": 0.0})

        t_rows.append(
            {
                "game_key": gkey,
                "game_date_et": gdate,
                "season": season_str,
                "team": tc,
                "opponent": opp,
                "is_home": is_h,
                "pts": int(r.get("points") or 0),
                "opp_pts": pts_by_team.get(opp, 0),
                "q1_pts": int(ls.get("period1Score") or 0),
                "q2_pts": int(ls.get("period2Score") or 0),
                "q3_pts": int(ls.get("period3Score") or 0),
                "q4_pts": int(ls.get("period4Score") or 0),
                "bench_pts": int(binfo["bench_pts"]),
                "bench_min": float(binfo["bench_min"]),
                "fgm": int(r.get("fieldGoalsMade") or 0),
                "fga": fga_val,
                "fg3m": int(r.get("threePointersMade") or 0),
                "fg3a": int(r.get("threePointersAttempted") or 0),
                "ftm": int(r.get("freeThrowsMade") or 0),
                "fta": fta_val,
                "oreb": oreb_val,
                "dreb": int(r.get("reboundsDefensive") or 0),
                "reb": int(r.get("reboundsTotal") or 0),
                "ast": int(r.get("assists") or 0),
                "stl": int(r.get("steals") or 0),
                "blk": int(r.get("blocks") or 0),
                "tov": tov_val,
                "pf": int(r.get("foulsPersonal") or 0),
                "possessions_est": float(_compute_possessions_est(fga_val, fta_val, oreb_val, tov_val)),
            }
        )
    team_box = pd.DataFrame(t_rows)

    # 3. Q4 margins from PlayByPlayV3
    # Note: PlayByPlayV3 leaves scoreHome/scoreAway as '' on non-scoring events; forward-fill!
    pbp_df = pd.DataFrame(pbp_data)
    if not pbp_df.empty and {"period", "scoreHome", "scoreAway"}.issubset(pbp_df.columns):
        sort_cols = [c for c in ("period", "actionNumber", "actionId") if c in pbp_df.columns]
        pbp_df = pbp_df.sort_values(sort_cols, kind="mergesort")
        pbp_df["h_s"] = pd.to_numeric(pbp_df["scoreHome"], errors="coerce").ffill().fillna(0).astype(int)
        pbp_df["a_s"] = pd.to_numeric(pbp_df["scoreAway"], errors="coerce").ffill().fillna(0).astype(int)

        q3_df = pbp_df[pbp_df["period"] == 3]
        if not q3_df.empty:
            entering_h = int(q3_df["h_s"].iloc[-1])
            entering_a = int(q3_df["a_s"].iloc[-1])
        else:
            h_ls = ls_by_team.get(home_team, {})
            a_ls = ls_by_team.get(away_team, {})
            entering_h = sum(int(h_ls.get(f"period{q}Score") or 0) for q in (1, 2, 3))
            entering_a = sum(int(a_ls.get(f"period{q}Score") or 0) for q in (1, 2, 3))

        q4_df = pbp_df[pbp_df["period"] == 4]
        max_m, min_m = compute_q4_margins_from_series(
            entering_h,
            entering_a,
            q4_df["h_s"].to_numpy(dtype=np.int32),
            q4_df["a_s"].to_numpy(dtype=np.int32),
        )
    else:
        h_ls = ls_by_team.get(home_team, {})
        a_ls = ls_by_team.get(away_team, {})
        entering_h = sum(int(h_ls.get(f"period{q}Score") or 0) for q in (1, 2, 3))
        entering_a = sum(int(a_ls.get(f"period{q}Score") or 0) for q in (1, 2, 3))
        end_h = entering_h + int(h_ls.get("period4Score") or 0)
        end_a = entering_a + int(a_ls.get("period4Score") or 0)
        max_m, min_m = compute_q4_margins_from_series(entering_h, entering_a, [end_h], [end_a])

    q4_margins = pd.DataFrame(
        [{"game_key": gkey, "q4_max_home_margin": max_m, "q4_min_home_margin": min_m}]
    )

    games_meta_df = pd.DataFrame(
        [
            {
                "game_key": gkey,
                "nba_game_id": nba_gid,
                "season": season_str,
                "season_type": season_type,
                "game_date_et": gdate,
                "home_team": home_team,
                "away_team": away_team,
                "is_overtime": is_ot,
            }
        ]
    )
    return games_meta_df, team_box, player_box, q4_margins
