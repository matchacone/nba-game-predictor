"""Curated per-target feature subsets, defaults, and Stage-2 Q1 stacking helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import TARGET_LABEL_COLUMNS

# Shared pre-game schedule & playoff context included in most target subsets
COMMON_CONTEXT: list[str] = [
    "is_playoffs",
    "is_playin",
    "rest_diff",
    "b2b_diff",
    "h_rest_days",
    "a_rest_days",
    "h_is_b2b",
    "a_is_b2b",
    "h_games_in_season",
    "a_games_in_season",
]

# Stage-2 features derived from Stage-1 out-of-fold (or live) Q1 home win probability
Q1_STACK_FEATURE_COLUMNS: tuple[str, ...] = (
    "stack_q1_closeness",
    "stack_q1_exp_loser_25_rate",
    "stack_q1_exp_loser_max_pts",
)

STAGE2_TARGETS: tuple[str, ...] = (
    "y_q6_both_lead_q4",
    "y_q10_loser_25plus",
)

STAGE1_TARGETS: tuple[str, ...] = tuple(
    t for t in TARGET_LABEL_COLUMNS if t not in STAGE2_TARGETS
)

# Curated last-10 feature subset per binary target (all names verified against FEATURE_COLUMNS)
TARGET_FEATURE_GROUPS: dict[str, list[str]] = {
    "y_q1_home_win": [
        "exp_pts_diff",
        "diff_avg_margin",
        "diff_win_rate",
        "diff_avg_pts",
        "diff_avg_opp_pts",
        "h_avg_margin",
        "a_avg_margin",
        "h_win_rate",
        "a_win_rate",
        "h_exp_pts",
        "a_exp_pts",
        "avg_possessions",
        "diff_tov_matchup",
        "diff_bench_pts",
        *COMMON_CONTEXT,
    ],
    "y_q2_two_plus_dd": [
        "sum_avg_team_dd",
        "sum_avg_opp_dd",
        "exp_total_dd",
        "avg_q2_2plus_dd_rate",
        "h_avg_team_dd",
        "a_avg_team_dd",
        "h_avg_opp_dd",
        "a_avg_opp_dd",
        "h_q2_2plus_dd_rate",
        "a_q2_2plus_dd_rate",
        "avg_possessions",
        "exp_total_pts",
        "abs_diff_margin",
        *COMMON_CONTEXT,
    ],
    "y_q3_home_bench_more": [
        "diff_bench_pts",
        "diff_bench_matchup",
        "diff_bench_min",
        "diff_q3_bench_more_rate",
        "h_avg_bench_pts",
        "a_avg_bench_pts",
        "h_avg_opp_bench_pts",
        "a_avg_opp_bench_pts",
        "h_avg_bench_min",
        "a_avg_bench_min",
        "h_q3_bench_more_rate",
        "a_q3_bench_more_rate",
        "diff_avg_margin",
        *COMMON_CONTEXT,
    ],
    "y_q4_home_more_tov": [
        "diff_tov_matchup",
        "diff_q4_more_tov_rate",
        "diff_tov",
        "h_avg_tov",
        "a_avg_tov",
        "h_avg_opp_tov",
        "a_avg_opp_tov",
        "h_q4_more_tov_rate",
        "a_q4_more_tov_rate",
        "diff_avg_margin",
        "exp_pts_diff",
        "avg_possessions",
        *COMMON_CONTEXT,
    ],
    "y_q5_home_more_pf": [
        "diff_pf_matchup",
        "diff_q5_more_pf_rate",
        "diff_pf",
        "h_avg_pf",
        "a_avg_pf",
        "h_avg_opp_pf",
        "a_avg_opp_pf",
        "h_q5_more_pf_rate",
        "a_q5_more_pf_rate",
        "diff_avg_margin",
        "exp_pts_diff",
        "avg_possessions",
        *COMMON_CONTEXT,
    ],
    "y_q6_both_lead_q4": [
        "abs_diff_margin",
        "abs_exp_pts_diff",
        "abs_diff_win_rate",
        "avg_q6_both_lead_q4_rate",
        "avg_close_game_rate",
        "avg_std_pts_margin",
        "h_q6_both_lead_q4_rate",
        "a_q6_both_lead_q4_rate",
        "avg_possessions",
        "is_playoffs",
        "stack_q1_closeness",
    ],
    "y_q7_both_q1_25plus": [
        "exp_total_pts",
        "h_exp_pts",
        "a_exp_pts",
        "sum_exp_q1_pts",
        "min_exp_q1_pts",
        "h_exp_q1_pts",
        "a_exp_q1_pts",
        "prod_q1_25_rate",
        "avg_q7_both_q1_25_rate",
        "h_avg_q1_pts",
        "a_avg_q1_pts",
        "h_avg_opp_q1_pts",
        "a_avg_opp_q1_pts",
        "avg_possessions",
        "h_q7_team_q1_25_rate",
        "a_q7_team_q1_25_rate",
        *COMMON_CONTEXT,
    ],
    "y_q8_any_30plus": [
        "sum_avg_team_max_pts",
        "max_avg_team_max_pts",
        "min_avg_team_max_pts",
        "sum_avg_opp_max_pts",
        "indep_p_any_30plus",
        "avg_q8_any_30plus_rate",
        "sum_q8_opp_30plus_rate",
        "avg_q10_team_25plus_rate",
        "h_avg_team_max_pts",
        "a_avg_team_max_pts",
        "h_q8_team_30plus_rate",
        "a_q8_team_30plus_rate",
        "exp_total_pts",
        "avg_possessions",
        "abs_diff_margin",
        *COMMON_CONTEXT,
    ],
    "y_q9_any_5plus_3pm": [
        "sum_avg_team_max_fg3m",
        "max_avg_team_max_fg3m",
        "sum_avg_opp_max_fg3m",
        "indep_p_any_5plus_3pm",
        "avg_q9_any_5plus_3pm_rate",
        "sum_q9_opp_5plus_3pm_rate",
        "h_avg_team_max_fg3m",
        "a_avg_team_max_fg3m",
        "h_q9_team_5plus_3pm_rate",
        "a_q9_team_5plus_3pm_rate",
        "exp_total_pts",
        "avg_possessions",
        *COMMON_CONTEXT,
    ],
    "y_q10_loser_25plus": [
        "sum_avg_team_max_pts",
        "min_avg_team_max_pts",
        "avg_q10_team_25plus_rate",
        "avg_q10_loser_25plus_rate",
        "underdog_avg_max_pts",
        "underdog_25plus_rate",
        "indep_p_any_30plus",
        "h_avg_team_max_pts",
        "a_avg_team_max_pts",
        "h_q10_team_25plus_rate",
        "a_q10_team_25plus_rate",
        "abs_diff_margin",
        "exp_total_pts",
        "avg_possessions",
        "stack_q1_exp_loser_25_rate",
        "stack_q1_exp_loser_max_pts",
    ],
}

# Default L2 regularization strength `C` per target (smaller C = stronger shrinkage).
# Feel free to tune these as you practice!
DEFAULT_LOGREG_C: dict[str, float] = {
    "y_q1_home_win": 0.2,
    "y_q2_two_plus_dd": 0.2,
    "y_q3_home_bench_more": 0.2,
    "y_q4_home_more_tov": 0.2,
    "y_q5_home_more_pf": 0.2,
    "y_q6_both_lead_q4": 0.05,  # Noisier target -> stronger regularization
    "y_q7_both_q1_25plus": 0.2,
    "y_q8_any_30plus": 0.2,
    "y_q9_any_5plus_3pm": 0.2,
    "y_q10_loser_25plus": 0.2,
}


def target_to_prob_col(target: str) -> str:
    """Convert target label column 'y_q1_home_win' -> 'p_q1_home_win'."""
    if target.startswith("y_"):
        return "p_" + target[2:]
    return f"p_{target}"


def get_target_features(target: str) -> list[str]:
    """Return a copy of the curated feature column list for `target`."""
    if target not in TARGET_FEATURE_GROUPS:
        raise KeyError(f"Unknown target column: {target!r}")
    return list(TARGET_FEATURE_GROUPS[target])


def add_q1_stack_features(df: pd.DataFrame, p_q1_home_win: np.ndarray | pd.Series) -> pd.DataFrame:
    """Append Stage-2 Q1-derived features (`Q6` closeness & `Q10` expected loser scoring).

    During training, `p_q1_home_win` MUST be out-of-fold predictions so Q6/Q10 never
    see in-sample Q1 predictions. During inference, it is the live Q1 prediction.
    """
    out = df.copy()
    p1 = np.clip(np.asarray(p_q1_home_win, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    out["stack_q1_closeness"] = np.abs(p1 - 0.5)
    out["stack_q1_exp_loser_25_rate"] = (
        p1 * out["a_q10_team_25plus_rate"].to_numpy(dtype=np.float64)
        + (1.0 - p1) * out["h_q10_team_25plus_rate"].to_numpy(dtype=np.float64)
    )
    out["stack_q1_exp_loser_max_pts"] = (
        p1 * out["a_avg_team_max_pts"].to_numpy(dtype=np.float64)
        + (1.0 - p1) * out["h_avg_team_max_pts"].to_numpy(dtype=np.float64)
    )
    return out
