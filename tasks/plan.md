# Implementation Plan: Q1–Q10 Modeling Pipeline (On Top of Last-10 Features)

## Overview

Build the probabilistic modeling, backtesting, persistence, and prediction layer (`src/models/` + `cli.py` subcommands) directly on top of the completed, leak-free rolling last-10 feature pipeline in [src/features/last10.py](file:///home/matchacone/arghh/nba-game-predictor/src/features/last10.py) and `data/processed/features_last10.parquet`.

The system trains **10 dedicated, calibrated binary probability models** (`y_q1_home_win` through `y_q10_loser_25plus`), evaluated strictly via chronological expanding-window seasonal cross-validation on **Brier Score**, **Brier Skill Score**, **Log Loss**, **ROC-AUC**, and **ECE**.

---

## Completed Foundation (Already In Repo)

- **Feature dataset:** `data/processed/features_last10.parquet` — `6,872` total rows, **`6,715` full-window rows** (`has_full_window == True`), **`141` numeric features** (`FEATURE_COLUMNS`), **0 NaNs** on full-window rows.
- **Train/serve parity helper:** `build_matchup_last10_features(matchups, team_logs, window=10)` produces the exact same `METADATA_COLUMNS + FEATURE_COLUMNS` (verified to `atol=1e-10` and identical dtypes on real `2026-11-25` games).
- **Dependencies installed:** `scikit-learn==1.9.1`, `lightgbm==4.7.0`, `scipy==1.18.1`, `joblib==1.6.0`.
- **Config paths ready:** `FEATURES_LAST10_PATH`, `MODELS_DIR`, `PREDICTIONS_DIR`, `TARGET_LABEL_COLUMNS`, `DEFAULT_RECENT_WINDOW = 10` in [config.py](file:///home/matchacone/arghh/nba-game-predictor/config.py).

---

## Exact Data Split & Validation Strategy

Filter to `df["has_full_window"]` (`6,715` games) sorted by `["game_date_et", "game_key"]`:

| Season | Full-Window Games | Role in Expanding-Window CV |
|---|---:|---|
| `2021-22` | 1,166 | Always in train |
| `2022-23` | 1,320 | Train for Folds 1–3 (optional Fold 0 val to generate `2022-23` OOF `p_q1`) |
| `2023-24` | 1,318 | **Fold 1 Val** (train: `2021-22..2022-23`, 2,486 rows) |
| `2024-25` | 1,320 | **Fold 2 Val** (train: `2021-22..2023-24`, 3,804 rows) |
| `2025-26` | 1,321 | **Fold 3 Val** (train: `2021-22..2024-25`, 5,124 rows) |
| `2026-27` | 270 | **Live Holdout** (train: `2021-22..2025-26`, 6,445 rows) |

- **Hard invariant:** Assert `train["game_date_et"].max() < val["game_date_et"].min()` on every fold.
- **Primary metrics per target + macro average across Q1–Q10:**
  - `brier`: $\frac{1}{N}\sum(p_i - y_i)^2$
  - `brier_skill`: $1 - \frac{\text{brier}}{\text{brier}_{\text{base}}}$ (where $\text{brier}_{\text{base}}$ uses the fold's expanding training-set positive rate)
  - `log_loss`: binary cross-entropy (probabilities clipped to `[1e-6, 1 - 1e-6]`)
  - `roc_auc`
  - `ece`: 10-bin Expected Calibration Error

---

## Per-Target Curated Feature Subsets (Grounded in Real Correlations)

Using all 141 features for every target invites overfitting on ~5k rows. Define curated, domain-grounded feature lists in `src/models/registry.py` (using exact names from `src/features/last10.py`):

- **Shared context (`COMMON_CONTEXT`):** `is_playoffs`, `is_playin`, `rest_diff`, `b2b_diff`, `h_rest_days`, `a_rest_days`, `h_is_b2b`, `a_is_b2b`, `h_games_in_season`, `a_games_in_season`
- **`y_q1_home_win` (strongest signal, `r = +0.303`):**
  `exp_pts_diff`, `diff_avg_margin`, `diff_win_rate`, `diff_avg_pts`, `diff_avg_opp_pts`, `h_avg_margin`, `a_avg_margin`, `h_win_rate`, `a_win_rate`, `h_exp_pts`, `a_exp_pts`, `avg_possessions`, `diff_tov_matchup`, `diff_bench_pts` + `COMMON_CONTEXT`
- **`y_q2_two_plus_dd` (`r = +0.200`, watch `2025-26/2026-27` drift):**
  `sum_avg_team_dd`, `sum_avg_opp_dd`, `exp_total_dd`, `avg_q2_2plus_dd_rate`, `h_avg_team_dd`, `a_avg_team_dd`, `h_avg_opp_dd`, `a_avg_opp_dd`, `h_q2_2plus_dd_rate`, `a_q2_2plus_dd_rate`, `avg_possessions`, `exp_total_pts`, `abs_diff_margin` + `COMMON_CONTEXT`
- **`y_q3_home_bench_more` (`r = +0.259`):**
  `diff_bench_pts`, `diff_bench_matchup`, `diff_bench_min`, `diff_q3_bench_more_rate`, `h_avg_bench_pts`, `a_avg_bench_pts`, `h_avg_opp_bench_pts`, `a_avg_opp_bench_pts`, `h_avg_bench_min`, `a_avg_bench_min`, `h_q3_bench_more_rate`, `a_q3_bench_more_rate`, `diff_avg_margin` + `COMMON_CONTEXT`
- **`y_q4_home_more_tov` (`r = +0.236`, 8.3% ties = 0):**
  `diff_tov_matchup`, `diff_q4_more_tov_rate`, `diff_tov`, `h_avg_tov`, `a_avg_tov`, `h_avg_opp_tov`, `a_avg_opp_tov`, `h_q4_more_tov_rate`, `a_q4_more_tov_rate`, `diff_avg_margin`, `exp_pts_diff`, `avg_possessions` + `COMMON_CONTEXT`
- **`y_q5_home_more_pf` (`r = +0.218`, 8.1% ties = 0):**
  `diff_pf_matchup`, `diff_q5_more_pf_rate`, `diff_pf`, `h_avg_pf`, `a_avg_pf`, `h_avg_opp_pf`, `a_avg_opp_pf`, `h_q5_more_pf_rate`, `a_q5_more_pf_rate`, `diff_avg_margin`, `exp_pts_diff`, `avg_possessions` + `COMMON_CONTEXT`
- **`y_q6_both_lead_q4` (low SNR `r = -0.059` → heavy regularization!):**
  `abs_diff_margin`, `abs_exp_pts_diff`, `abs_diff_win_rate`, `avg_q6_both_lead_q4_rate`, `avg_close_game_rate`, `avg_std_pts_margin`, `h_q6_both_lead_q4_rate`, `a_q6_both_lead_q4_rate`, `avg_possessions`, `is_playoffs` + **Stage-2 OOF feature:** `stack_q1_closeness = abs(p_q1 - 0.5)`
- **`y_q7_both_q1_25plus` (`r = +0.155`):**
  `exp_total_pts`, `h_exp_pts`, `a_exp_pts`, `sum_exp_q1_pts`, `min_exp_q1_pts`, `h_exp_q1_pts`, `a_exp_q1_pts`, `prod_q1_25_rate`, `avg_q7_both_q1_25_rate`, `h_avg_q1_pts`, `a_avg_q1_pts`, `h_avg_opp_q1_pts`, `a_avg_opp_q1_pts`, `avg_possessions`, `h_q7_team_q1_25_rate`, `a_q7_team_q1_25_rate` + `COMMON_CONTEXT`
- **`y_q8_any_30plus` (`r = +0.205`):**
  `sum_avg_team_max_pts`, `max_avg_team_max_pts`, `min_avg_team_max_pts`, `sum_avg_opp_max_pts`, `indep_p_any_30plus`, `avg_q8_any_30plus_rate`, `sum_q8_opp_30plus_rate`, `avg_q10_team_25plus_rate`, `h_avg_team_max_pts`, `a_avg_team_max_pts`, `h_q8_team_30plus_rate`, `a_q8_team_30plus_rate`, `exp_total_pts`, `avg_possessions`, `abs_diff_margin` + `COMMON_CONTEXT`
- **`y_q9_any_5plus_3pm` (`r = +0.163`):**
  `sum_avg_team_max_fg3m`, `max_avg_team_max_fg3m`, `sum_avg_opp_max_fg3m`, `indep_p_any_5plus_3pm`, `avg_q9_any_5plus_3pm_rate`, `sum_q9_opp_5plus_3pm_rate`, `h_avg_team_max_fg3m`, `a_avg_team_max_fg3m`, `h_q9_team_5plus_3pm_rate`, `a_q9_team_5plus_3pm_rate`, `exp_total_pts`, `avg_possessions` + `COMMON_CONTEXT`
- **`y_q10_loser_25plus` (`r = +0.157`):**
  `sum_avg_team_max_pts`, `min_avg_team_max_pts`, `avg_q10_team_25plus_rate`, `avg_q10_loser_25plus_rate`, `underdog_avg_max_pts`, `underdog_25plus_rate`, `indep_p_any_30plus`, `h_avg_team_max_pts`, `a_avg_team_max_pts`, `h_q10_team_25plus_rate`, `a_q10_team_25plus_rate`, `abs_diff_margin`, `exp_total_pts`, `avg_possessions` + **Stage-2 OOF features:** `stack_q1_exp_loser_25_rate = p_q1 * a_q10_team_25plus_rate + (1 - p_q1) * h_q10_team_25plus_rate` and `stack_q1_exp_loser_max_pts = p_q1 * a_avg_team_max_pts + (1 - p_q1) * h_avg_team_max_pts`

---

## Architecture Decisions

1. **Module Layout (`src/models/`):**
   - `src/models/validation.py` — Temporal CV splitter, metric functions (`brier`, `brier_skill`, `log_loss`, `roc_auc`, `ece`), naive base-rate benchmark, and L2 Logistic Regression baseline runner.
   - `src/models/registry.py` — `TARGET_FEATURE_GROUPS`, model hyperparameter presets per target (extra-strong regularization on `Q6`, optional season recency decay weights for `Q2`), and Stage-2 stacking feature helper `add_q1_stack_features(df, p_q1)`.
   - `src/models/ensemble.py` — `TargetBinaryModel` class wrapping:
     - `Pipeline([SimpleImputer(median), StandardScaler(), LogisticRegression(C=...)])`
     - `LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=80, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0)` with temporal inner-split early stopping (last 15% of training dates)
     - Learned convex blend weight $w \in [0, 1]$ (`w * p_lgbm + (1 - w) * p_logreg`, found via 1D grid/scipy minimization on inner temporal validation Log Loss — naturally sets $w \approx 0$ on noisy targets like `Q6` if trees don't help!)
     - Optional Platt/Sigmoid post-hoc calibration (only applied when it improves OOF Log Loss/Brier)
   - `src/models/train.py` — Full two-stage CV backtest orchestrator (Stage 1: `Q1` + independent targets → OOF `p_q1`; Stage 2: `Q6`, `Q10` using OOF `p_q1`), final refit on all completed games, and versioned bundle save/load (`models/artifacts/<timestamp>/` + `models/latest/` with `manifest.json` + `bundle.joblib`).
   - `src/models/predict.py` — Loads `models/latest/`, accepts `upcoming_slate.parquet` or manual `--matchups "LAL@BOS,OKC@DEN" --date YYYY-MM-DD`, calls `build_matchup_last10_features()`, runs Stage 1 + Stage 2 inference, optionally applies live log-odds market blend for `Q1`, surfaces any `upcoming_injuries.parquet` notes, and exports `data/processed/predictions/predictions_<date>.{parquet,csv}`.

2. **Why Logistic + Shallow LightGBM Blend (Not Deep Trees Alone):**
   - On 10-game rolling averages with 2.5k–6.4k rows, L2 Logistic Regression is tough to beat on linear/additive targets (`Q1`, `Q3`, `Q4`, `Q5`, `Q6`), whereas shallow LightGBM captures threshold/nonlinear interactions (`Q7` min-threshold, `Q8`/`Q9`/`Q10` pace × star scorer interactions). Blending them with an inner-validated weight $w \in [0, 1]$ gives you the best of both without ever underperforming Logistic Regression.

3. **Zero-Leakage Discipline for Stacking & Calibration:**
   - Never fit `Q6` or `Q10` on in-sample `Q1` predictions. Generate strictly chronological OOF `p_q1` via inner temporal folds (or expanding-window prior folds) when training Stage 2, and use the refitted `Q1` model's `predict_proba` at validation/inference time.

---

## Dependency Graph

```
[Done] data/processed/features_last10.parquet + src/features/last10.py
    │
    └── Step 1: src/models/validation.py (Temporal CV + metrics + BaseRate & LogReg baselines)
            │
            └── Step 2: src/models/registry.py + src/models/ensemble.py
                        (Per-target feature subsets, LogReg+LGBM blend, Q1->Q6/Q10 stack, calibration)
                    │
                    └── Step 3: src/models/train.py + cli.py (`backtest` & `train`)
                            │
                            └── Step 4: src/models/predict.py + cli.py (`predict`)
                                    │
                                    └── Step 5: Optional market-odds blend, E2E test & README.md
```

---

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Trees overfitting low-SNR targets (especially `Q6`) | **High** — worse Brier/LogLoss than base rate | Optimize blend weight $w \in [0, 1]$ on temporal inner val; allow $w=0$ (pure regularized Logistic Regression) automatically whenever LightGBM doesn't beat LogReg. |
| `Q2` calibration drift (`58%` in 2021–25 → `47.5%` in 2025–27) | **Med** — systematically high `p_q2` on `2025-26`/`2026-27` | Compare unweighted vs. season-decay sample weights (`decay=0.75..0.90` per prior season) in `backtest` and inspect `2025-26` + `2026-27` ECE specifically. |
| Stacking leakage (`Q1 -> Q6/Q10`) | **High** — inflated CV on `Q6`/`Q10` | Generate `Q1` predictions for `Q6`/`Q10` training rows strictly out-of-fold; assert `p_q1` for date `d` never saw labels from `>= d`. |
| Feature schema drift between `train` and `predict` | **Med** — silent wrong predictions | Store exact `feature_columns`, `window`, and `target_feature_groups` in `models/latest/manifest.json` and assert exact column presence at `predict` time. |
| Sudden star injury not yet reflected in last-10 stats | **Med** — blind spot on game night | Print `Out`/`Doubtful`/`Questionable` players from `upcoming_injuries.parquet` beside each game's predictions in `cli.py predict`. |

---

## Success Criteria (Definition of Done for Modeling)

- [ ] All 10 targets beat naive expanding base-rate **Brier Score** and **Log Loss** on aggregated OOF CV (`2023-24`, `2024-25`, `2025-26`) and remain well-calibrated on the `2026-27` holdout (`overall ECE < 0.035`).
- [ ] Zero NaNs, zero infinite values, all predicted probabilities strictly inside `(0.01, 0.99)`.
- [ ] Full CLI workflow runs end-to-end cleanly: `python cli.py build-features` → `backtest` → `train` → `predict`.
- [ ] All unit & integration tests pass (`pytest -q`).
