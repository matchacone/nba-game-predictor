"""Automated data integrity checks and spot-check verification report.

Checks:
  1. Zero duplicate game_key values in games_master and exact 2:1 row alignment with team_box.
  2. Zero nulls in all 10 y_q* target columns.
  3. Odds merge rate (%) per season and a log of any unmatched games.
  4. Empirical base rates (%) per season for all 10 y_q* labels.
  5. Automated spot-check printout of 3 random games verifying y_q6_both_lead_q4 directly
     against raw Q4 play-by-play score transitions and y_q3_home_bench_more against
     player starter/bench sums.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    GAMES_MASTER_PATH,
    NBA_API_RAW_DIR,
    PLAYER_BOX_PATH,
    SDV_RAW_DIR,
    TARGET_LABEL_COLUMNS,
    TEAM_BOX_PATH,
)
from src.utils.teams import normalize_team_code
from src.utils.time_utils import make_game_key, season_str_to_end_year, series_to_game_date_et


def _load_raw_q4_transitions(
    game_row: pd.Series,
    sdv_pbp_cache: dict[int, pd.DataFrame],
    sdv_sched_cache: dict[int, pd.DataFrame],
) -> tuple[str, tuple[int, int] | None, list[tuple[str, int, int, int]]]:
    """Load raw Q4 score transitions directly from cached raw PBP for a single game.

    Returns (source_name, entering_q4_score, [(clock, home_score, away_score, margin), ...]).
    """
    gkey = str(game_row["game_key"])
    nba_gid = game_row.get("nba_game_id")

    # Check cached nba_api PlayByPlayV3 first if present
    if pd.notna(nba_gid) and str(nba_gid).strip():
        pbp_json = NBA_API_RAW_DIR / f"play_by_play_v3_{str(nba_gid).strip()}.json"
        if pbp_json.exists():
            with pbp_json.open("r", encoding="utf-8") as f:
                actions = json.load(f)
            df = pd.DataFrame(actions)
            if not df.empty and {"period", "scoreHome", "scoreAway"}.issubset(df.columns):
                sort_cols = [c for c in ("period", "actionNumber", "actionId") if c in df.columns]
                df = df.sort_values(sort_cols, kind="mergesort")
                df["h_s"] = pd.to_numeric(df["scoreHome"], errors="coerce").ffill().fillna(0).astype(int)
                df["a_s"] = pd.to_numeric(df["scoreAway"], errors="coerce").ffill().fillna(0).astype(int)
                q3 = df[df["period"] == 3]
                entering = (int(q3["h_s"].iloc[-1]), int(q3["a_s"].iloc[-1])) if not q3.empty else (0, 0)
                q4 = df[df["period"] == 4]
                transitions = _extract_score_changes(
                    q4["clock"].astype(str).tolist(),
                    q4["h_s"].tolist(),
                    q4["a_s"].tolist(),
                    entering,
                )
                return f"nba_api PlayByPlayV3 ({pbp_json.name})", entering, transitions

    # Otherwise inspect cached SportsDataverse raw PBP Parquet for that season
    end_yr = season_str_to_end_year(str(game_row["season"]))
    sched_path = SDV_RAW_DIR / f"nba_schedule_{end_yr}.parquet"
    pbp_path = SDV_RAW_DIR / f"play_by_play_{end_yr}.parquet"
    if not sched_path.exists() or not pbp_path.exists():
        return "raw PBP unavailable locally", None, []

    if end_yr not in sdv_sched_cache:
        s = pd.read_parquet(sched_path)
        s["home_norm"] = s["home_abbreviation"].map(normalize_team_code)
        s["away_norm"] = s["away_abbreviation"].map(normalize_team_code)
        if "game_date_time" in s.columns and s["game_date_time"].notna().any():
            s["gdate_et"] = series_to_game_date_et(s["game_date_time"])
        else:
            s["gdate_et"] = series_to_game_date_et(s["game_date"])
        s = s[s["home_norm"].notna() & s["away_norm"].notna()].copy()
        s["gkey"] = [
            make_game_key(d, h, a) for d, h, a in zip(s["gdate_et"], s["home_norm"], s["away_norm"])
        ]
        sdv_sched_cache[end_yr] = s[["game_id", "gkey"]].drop_duplicates(subset=["gkey"])

    if end_yr not in sdv_pbp_cache:
        sdv_pbp_cache[end_yr] = pd.read_parquet(
            pbp_path,
            columns=[
                "game_id",
                "period_number",
                "game_play_number",
                "sequence_number",
                "clock_display_value",
                "home_score",
                "away_score",
            ],
        )

    sched_match = sdv_sched_cache[end_yr]
    hit = sched_match[sched_match["gkey"] == gkey]
    if hit.empty:
        return f"SDV schedule_{end_yr} (game_key not found)", None, []

    espn_gid = int(hit["game_id"].iloc[0])
    pbp_df = sdv_pbp_cache[end_yr]
    g_pbp = pbp_df[pbp_df["game_id"] == espn_gid].sort_values(
        ["period_number", "game_play_number", "sequence_number"], kind="mergesort"
    )
    q3 = g_pbp[g_pbp["period_number"] == 3]
    entering = (int(q3["home_score"].iloc[-1]), int(q3["away_score"].iloc[-1])) if not q3.empty else (0, 0)
    q4 = g_pbp[g_pbp["period_number"] == 4]
    transitions = _extract_score_changes(
        q4["clock_display_value"].astype(str).tolist(),
        q4["home_score"].astype(int).tolist(),
        q4["away_score"].astype(int).tolist(),
        entering,
    )
    return f"SDV {pbp_path.name} (espn_game_id={espn_gid})", entering, transitions


def _extract_score_changes(
    clocks: list[str],
    home_scores: list[int],
    away_scores: list[int],
    entering: tuple[int, int],
) -> list[tuple[str, int, int, int]]:
    """Collapse consecutive identical scores into score-change transitions during Q4."""
    transitions: list[tuple[str, int, int, int]] = []
    prev_h, prev_a = entering
    for clk, hs, as_ in zip(clocks, home_scores, away_scores):
        if hs != prev_h or as_ != prev_a:
            transitions.append((clk, hs, as_, hs - as_))
            prev_h, prev_a = hs, as_
    return transitions


def run_verification(
    *,
    master_path: Path = GAMES_MASTER_PATH,
    team_box_path: Path = TEAM_BOX_PATH,
    player_box_path: Path = PLAYER_BOX_PATH,
    spot_check_count: int = 3,
    seed: int | None = None,
    max_unmatched_log: int = 20,
) -> bool:
    """Run all 5 required data integrity checks and print a structured report.

    Returns True if all hard integrity invariants pass, False otherwise.
    """
    for p in (master_path, team_box_path, player_box_path):
        if not p.exists():
            raise FileNotFoundError(f"Required processed table missing: {p}")

    gm = pd.read_parquet(master_path)
    tb = pd.read_parquet(team_box_path)
    pb = pd.read_parquet(player_box_path)

    all_passed = True
    print("=" * 80)
    print("NBA DATA PIPELINE VERIFICATION REPORT")
    print("=" * 80)
    print(f"games_master : {len(gm):,} rows ({gm['game_date_et'].min()} .. {gm['game_date_et'].max()})")
    print(f"team_box     : {len(tb):,} rows")
    print(f"player_box   : {len(pb):,} rows")

    # ------------------------------------------------------------------
    # CHECK 1: Zero duplicate game_key & exact 2:1 alignment with team_box
    # ------------------------------------------------------------------
    print("\n[1] KEY UNIQUENESS & 2:1 ALIGNMENT")
    dup_master = int(gm["game_key"].duplicated().sum())
    tb_counts = tb.groupby("game_key").size()
    non_two = tb_counts[tb_counts != 2]
    master_keys = set(gm["game_key"])
    tb_keys = set(tb["game_key"])
    missing_in_tb = master_keys - tb_keys
    extra_in_tb = tb_keys - master_keys
    ratio_ok = len(tb) == 2 * len(gm)

    check1_ok = (
        dup_master == 0
        and len(non_two) == 0
        and len(missing_in_tb) == 0
        and len(extra_in_tb) == 0
        and ratio_ok
    )
    all_passed = all_passed and check1_ok
    print(f"  Duplicate game_key in games_master : {dup_master}")
    print(f"  games_master : team_box row ratio  : {len(gm)} : {len(tb)} (expected 1:2 -> {'PASS' if ratio_ok else 'FAIL'})")
    print(f"  Games with != 2 team_box rows      : {len(non_two)}")
    print(f"  Missing in team_box / Extra in tb  : {len(missing_in_tb)} / {len(extra_in_tb)}")
    print(f"  Status                             : {'PASS' if check1_ok else 'FAIL'}")

    # ------------------------------------------------------------------
    # CHECK 2: Zero nulls in all 10 y_q* target columns
    # ------------------------------------------------------------------
    print("\n[2] TARGET LABEL NULL & VALUE CHECK (y_q1 .. y_q10)")
    null_counts = {col: int(gm[col].isna().sum()) for col in TARGET_LABEL_COLUMNS}
    invalid_vals = {
        col: int((~gm[col].isin([0, 1])).sum()) for col in TARGET_LABEL_COLUMNS
    }
    check2_ok = all(v == 0 for v in null_counts.values()) and all(
        v == 0 for v in invalid_vals.values()
    )
    all_passed = all_passed and check2_ok
    for col in TARGET_LABEL_COLUMNS:
        print(f"  {col:<22} nulls={null_counts[col]}  non_binary={invalid_vals[col]}  dtype={gm[col].dtype}")
    print(f"  Status                 : {'PASS' if check2_ok else 'FAIL'}")

    # ------------------------------------------------------------------
    # CHECK 3: Odds merge rate (%) per season & unmatched games log
    # ------------------------------------------------------------------
    print("\n[3] ODDS MERGE RATE (%) BY SEASON")
    has_odds = gm[["p_fair_home_close", "spread_home_close", "total_close"]].notna().any(axis=1)
    gm_odds = gm.assign(_has_odds=has_odds)
    for season, grp in gm_odds.groupby("season", sort=True):
        matched = int(grp["_has_odds"].sum())
        total = len(grp)
        pct = 100.0 * matched / total if total else 0.0
        print(f"  {season}: {matched:4d} / {total:4d} ({pct:6.2f}%)")
    total_matched = int(has_odds.sum())
    overall_pct = 100.0 * total_matched / len(gm) if len(gm) else 0.0
    print(f"  OVERALL: {total_matched:,} / {len(gm):,} ({overall_pct:.2f}%)")

    unmatched = gm[~has_odds][["game_key", "season", "season_type"]]
    if len(unmatched) > 0:
        print(f"  Unmatched games count: {len(unmatched):,}")
        sample_unmatched = unmatched.head(max_unmatched_log)
        print(f"  First {len(sample_unmatched)} unmatched game_keys:")
        for _, urow in sample_unmatched.iterrows():
            print(f"    - {urow['game_key']} ({urow['season']}, {urow['season_type']})")
        if len(unmatched) > max_unmatched_log:
            print(f"    ... ({len(unmatched) - max_unmatched_log:,} more unmatched games)")
    else:
        print("  Unmatched games count: 0")

    # ------------------------------------------------------------------
    # CHECK 4: Empirical base rates (%) per season for all 10 y_q* labels
    # ------------------------------------------------------------------
    print("\n[4] EMPIRICAL BASE RATES (%) BY SEASON")
    rates = gm.groupby("season", sort=True)[TARGET_LABEL_COLUMNS].mean() * 100.0
    overall_rates = (gm[TARGET_LABEL_COLUMNS].mean() * 100.0).to_frame("OVERALL").T
    rates_table = pd.concat([rates, overall_rates])
    # Shorten column headers slightly for readable terminal width
    short_names = {
        "y_q1_home_win": "Q1_HmW",
        "y_q2_two_plus_dd": "Q2_2+DD",
        "y_q3_home_bench_more": "Q3_HmBn",
        "y_q4_home_more_tov": "Q4_HmTO",
        "y_q5_home_more_pf": "Q5_HmPF",
        "y_q6_both_lead_q4": "Q6_Q4Ld",
        "y_q7_both_q1_25plus": "Q7_Q125",
        "y_q8_any_30plus": "Q8_30+",
        "y_q9_any_5plus_3pm": "Q9_5+3M",
        "y_q10_loser_25plus": "Q10_L25",
    }
    print(rates_table.rename(columns=short_names).round(1).to_string())

    # ------------------------------------------------------------------
    # CHECK 5: Automated spot-check of 3 random games
    # ------------------------------------------------------------------
    print(f"\n[5] AUTOMATED SPOT-CHECK ({spot_check_count} RANDOM GAMES)")
    rng = random.Random(seed)
    sample_indices = rng.sample(range(len(gm)), k=min(spot_check_count, len(gm)))
    sdv_pbp_cache: dict[int, pd.DataFrame] = {}
    sdv_sched_cache: dict[int, pd.DataFrame] = {}

    spot_ok = True
    for idx in sample_indices:
        row = gm.iloc[idx]
        gkey = str(row["game_key"])
        print(f"\n  --- Game: {gkey} (season={row['season']}, type={row['season_type']}, OT={row['is_overtime']}) ---")
        print(
            f"      Final Score: {row['home_team']} {row['home_pts']} - {row['away_pts']} {row['away_team']} "
            f"(Q1: {row['home_q1_pts']}-{row['away_q1_pts']})"
        )

        # Verify y_q3_home_bench_more directly against player_box starter/bench sums
        g_pb = pb[pb["game_key"] == gkey]
        h_bench = int(g_pb[(g_pb["is_home"]) & (~g_pb["is_starter"])]["pts"].sum())
        a_bench = int(g_pb[(~g_pb["is_home"]) & (~g_pb["is_starter"])]["pts"].sum())
        h_start = int(g_pb[(g_pb["is_home"]) & (g_pb["is_starter"])]["pts"].sum())
        a_start = int(g_pb[(~g_pb["is_home"]) & (g_pb["is_starter"])]["pts"].sum())
        expected_q3 = int(h_bench > a_bench)
        q3_match = (
            h_bench == int(row["home_bench_pts"])
            and a_bench == int(row["away_bench_pts"])
            and expected_q3 == int(row["y_q3_home_bench_more"])
        )
        spot_ok = spot_ok and q3_match
        print(
            f"      [Q3 Bench] {row['home_team']} starters={h_start}, bench={h_bench} | "
            f"{row['away_team']} starters={a_start}, bench={a_bench} | "
            f"y_q3_home_bench_more={row['y_q3_home_bench_more']} (expected={expected_q3}) -> "
            f"{'PASS' if q3_match else 'FAIL'}"
        )

        # Verify y_q6_both_lead_q4 directly against raw Q4 PBP score transitions
        src_name, entering, transitions = _load_raw_q4_transitions(row, sdv_pbp_cache, sdv_sched_cache)
        if entering is not None:
            all_margins = [entering[0] - entering[1]] + [t[3] for t in transitions]
            raw_max = max(all_margins)
            raw_min = min(all_margins)
            expected_q6 = int(raw_max > 0 and raw_min < 0)
            q6_match = (
                raw_max == int(row["q4_max_home_margin"])
                and raw_min == int(row["q4_min_home_margin"])
                and expected_q6 == int(row["y_q6_both_lead_q4"])
            )
            spot_ok = spot_ok and q6_match
            print(f"      [Q6 Raw PBP] Source: {src_name}")
            print(
                f"      Entering Q4: {row['home_team']} {entering[0]} - {entering[1]} {row['away_team']} "
                f"(margin={entering[0] - entering[1]:+d})"
            )
            # Show key transitions (first 3, any sign-flip/lead-change transitions, and last 2)
            preview = transitions[:3]
            sign_flips = []
            prev_m = entering[0] - entering[1]
            for tr in transitions:
                if (prev_m <= 0 < tr[3]) or (prev_m >= 0 > tr[3]):
                    sign_flips.append(tr)
                prev_m = tr[3]
            if sign_flips:
                print(
                    "      Q4 Lead-change transitions: "
                    + ", ".join(f"{clk} {hs}-{as_}({m:+d})" for clk, hs, as_, m in sign_flips[:6])
                )
            elif preview:
                print(
                    "      Q4 Sample score transitions: "
                    + ", ".join(f"{clk} {hs}-{as_}({m:+d})" for clk, hs, as_, m in preview)
                    + (f" ... {transitions[-1][0]} {transitions[-1][1]}-{transitions[-1][2]}({transitions[-1][3]:+d})" if len(transitions) > 3 else "")
                )
            print(
                f"      Q4 raw margins: max={raw_max:+d}, min={raw_min:+d} | "
                f"stored: max={int(row['q4_max_home_margin']):+d}, min={int(row['q4_min_home_margin']):+d} | "
                f"y_q6_both_lead_q4={row['y_q6_both_lead_q4']} (expected={expected_q6}) -> "
                f"{'PASS' if q6_match else 'FAIL'}"
            )
        else:
            print(f"      [Q6 Raw PBP] Skipped ({src_name})")

    all_passed = all_passed and spot_ok
    print("\n" + "=" * 80)
    print(f"OVERALL VERIFICATION STATUS: {'PASS' if all_passed else 'FAIL'}")
    print("=" * 80)
    return all_passed
