# Modeling Implementation Task Checklist

> Companion to [tasks/plan.md](file:///home/matchacone/arghh/nba-game-predictor/tasks/plan.md).
> **Status:** Phases 1–2 (Foundation & Last-10 Feature Pipeline) are **complete** (`19/19` tests passing, `features_last10.parquet` built with `141` verified features). Start at **Step 1 (Task 4)** below.

---

## Completed: Phases 1–2 (Foundation & Feature Pipeline)
- [x] **Task 1:** ML dependencies (`scikit-learn`, `lightgbm`, `scipy`, `joblib`) + `config.py` paths
- [x] **Task 2:** Refactored `src/transform/team_recent.py` (`build_team_game_logs`, `summarize_team_window`)
- [x] **Task 3:** Built leak-free `src/features/last10.py` (`141` features, `cli.py build-features`, zero-leakage & train/serve parity tests)

---

## Phase 3: Validation, Baselines & Calibrated Q1–Q10 Models

### Task 4 (Step 1): Build expanding-window seasonal CV, metrics suite, and Logistic Regression baselines
**Description:** Create `src/models/__init__.py` and `src/models/validation.py` with:
- `get_expanding_season_folds(df)` returning chronological splits:
  - Fold 1: Train `2021-22..2022-23` (2,486 rows) → Val `2023-24` (1,318 rows)
  - Fold 2: Train `2021-22..2023-24` (3,804 rows) → Val `2024-25` (1,320 rows)
  - Fold 3: Train `2021-22..2024-25` (5,124 rows) → Val `2025-26` (1,321 rows)
  - Holdout: Train `2021-22..2025-26` (6,445 rows) → Test `2026-27` (270 rows)
- `evaluate_predictions(y_true, y_prob, base_rate)` returning `brier`, `brier_skill`, `log_loss`, `roc_auc`, `ece` (10-bin).
- `run_baseline_benchmark(df)` evaluating (a) expanding training base-rate constant predictor and (b) standardized L2 `LogisticRegression(C=0.2)` across all 10 targets, printing a clean comparison table.

**Acceptance criteria:**
- [ ] Every fold asserts `train["game_date_et"].max() < val["game_date_et"].min()` and filters to `has_full_window == True`.
- [ ] All 5 metric functions are unit-tested on edge cases (perfect, constant base rate, overconfident/miscalibrated predictions, boundary clipping).
- [ ] Running the baseline benchmark on `features_last10.parquet` outputs a clear 10-target table establishing the exact Brier/LogLoss floor to beat in Task 5.

**Verification:**
- [ ] Tests pass: `.venv/bin/pytest tests/test_validation.py -q`
- [ ] Manual check: run `run_baseline_benchmark` on `data/processed/features_last10.parquet` and record baseline Brier & Log Loss for all 10 targets.

**Dependencies:** Completed Task 3 (`features_last10.parquet`)

**Files likely touched:**
- `src/models/__init__.py`
- `src/models/validation.py`
- `tests/test_validation.py`

**Estimated scope:** Medium (3 files)

---

### Task 5 (Step 2): Implement per-target feature registry, LogReg + LightGBM blend, Q1→Q6/Q10 stacking & calibration
**Description:** Create `src/models/registry.py` and `src/models/ensemble.py`:
- `registry.py`:
  - `TARGET_FEATURE_GROUPS: dict[str, list[str]]` mapping each of `y_q1_home_win`..`y_q10_loser_25plus` to its curated feature list from `tasks/plan.md` (validated against `FEATURE_COLUMNS` at import/test time).
  - `TARGET_MODEL_CONFIGS: dict[str, dict]` storing per-target regularization (`logreg_c`, `lgbm_params`, `season_decay`, `enable_calibration`).
  - `add_q1_stack_features(df, p_q1)` computing `stack_q1_closeness`, `stack_q1_exp_loser_25_rate`, and `stack_q1_exp_loser_max_pts`.
- `ensemble.py`:
  - `TargetBinaryModel(target_col, feature_cols, config)` implementing `.fit(train_df)` and `.predict_proba(df)`:
    - Splits `train_df` temporally (first 85% inner-train / last 15% inner-val) to tune LightGBM early stopping, learn the optimal convex blend weight $w \in [0, 1]$ (`w * p_lgbm + (1 - w) * p_logreg`) minimizing inner-val Log Loss/Brier, and optionally fit a Platt/Sigmoid calibrator if it improves inner-val Log Loss.
    - Refits Logistic Regression + LightGBM (using best iteration count) on 100% of `train_df` while applying the learned blend weight & calibrator.
  - `MultiTargetPipeline` orchestrating Stage 1 (`y_q1_home_win` + `Q2, Q3, Q4, Q5, Q7, Q8, Q9`), generating leak-free chronological OOF `p_q1` for training Stage 2 (`Q6`, `Q10`), and exposing clean `.fit(df)` / `.predict_proba(df) -> pd.DataFrame` returning `p_q1_home_win .. p_q10_loser_25plus`.

**Acceptance criteria:**
- [ ] Every feature in `TARGET_FEATURE_GROUPS` exists in `FEATURE_COLUMNS` (or the documented Stage-2 stack columns) — verified by unit test.
- [ ] `MultiTargetPipeline.predict_proba()` returns finite probabilities strictly in `(0, 1)` for all 10 targets with zero NaNs.
- [ ] Stage-2 stacking uses strictly chronological out-of-fold `p_q1` during training (verified by unit test).
- [ ] On expanding-window CV (`2023-24..2025-26`), `MultiTargetPipeline` improves over the naive base rate across targets and matches or beats standalone Logistic Regression on mean OOF Brier Score & Log Loss.

**Verification:**
- [ ] Tests pass: `.venv/bin/pytest tests/test_models.py -q`
- [ ] Manual check: inspect learned blend weights `w` per target (confirm `Q6` leans heavily on regularized LogReg and doesn't overfit) and inspect `Q2` calibration on `2025-26` + `2026-27` (tune `season_decay` if helpful).

**Dependencies:** Task 4

**Files likely touched:**
- `src/models/registry.py`
- `src/models/ensemble.py`
- `tests/test_models.py`

**Estimated scope:** Medium (3 files)

---

### Task 6 (Step 3): Add versioned model persistence and `backtest` / `train` CLI subcommands
**Description:** Create `src/models/train.py` and wire two new subcommands in `cli.py`:
- `run_backtest(features_path, window=10)` — runs all 3 CV folds + `2026-27` holdout using `MultiTargetPipeline`, prints per-season and overall Brier / Skill% / LogLoss / AUC / ECE tables, and writes `models/backtest_report.json` + `models/oof_predictions.parquet`.
- `train_and_save(features_path, window=10, cutoff_date=None)` — fits `MultiTargetPipeline` on all `has_full_window` games (up to `cutoff_date` if given), saves `bundle.joblib` + `manifest.json` (window size, feature columns, training date range, game count, OOF metrics) to `models/artifacts/<timestamp>/` and updates `models/latest/`.
- `load_model_bundle(model_dir=MODELS_DIR / "latest")` — loads bundle + manifest cleanly.
- Wire `python cli.py backtest [--window 10]` and `python cli.py train [--window 10] [--cutoff YYYY-MM-DD]` in `cli.py`.

**Acceptance criteria:**
- [ ] `python cli.py backtest` prints the full 10-target table (Folds 1–3 + `2026-27` holdout) and saves `models/backtest_report.json` + `models/oof_predictions.parquet`.
- [ ] `python cli.py train` writes a valid `models/latest/bundle.joblib` and `models/latest/manifest.json`.
- [ ] Reloading `models/latest/` reproduces in-memory `predict_proba` outputs to `atol=1e-12`.

**Verification:**
- [ ] Tests pass: `.venv/bin/pytest tests/test_train_persistence.py -q`
- [ ] CLI check: `.venv/bin/python cli.py backtest` and `.venv/bin/python cli.py train` both exit `0`.

**Dependencies:** Task 5

**Files likely touched:**
- `src/models/train.py`
- `cli.py`
- `tests/test_train_persistence.py`

**Estimated scope:** Medium (3 files)

---

### Checkpoint 3: Modeling & Backtest
- [ ] `.venv/bin/pytest -q` passes all tests
- [ ] `python cli.py backtest` reviewed: all 10 targets calibrated (overall ECE < 0.035) and beating naive baseline
- [ ] `models/latest/` artifact saved and reload-verified

---

## Phase 4: Prediction CLI & Polish

### Task 7 (Step 4): Build upcoming-game `predict` pipeline and `cli.py predict`
**Description:** Create `src/models/predict.py` and wire `python cli.py predict` in `cli.py`:
- Accepts either `upcoming_slate.parquet` (default when present and non-empty) OR manual matchups via `--matchups "LAL@BOS,OKC@DEN" --date YYYY-MM-DD`.
- Builds `team_logs` via `build_team_game_logs()` and matchup features via `build_matchup_last10_features(..., window=manifest["window"])`.
- Validates feature columns match `manifest.json`, runs `bundle.predict_proba(features)`, prints a formatted Q1–Q10 probability table, logs any `Out`/`Doubtful`/`Questionable` injury alerts from `upcoming_injuries.parquet` if present, and saves `data/processed/predictions/predictions_<date>.parquet` & `.csv`.

**Acceptance criteria:**
- [ ] Works both from `upcoming_slate.parquet` and offline via `--matchups "AWAY@HOME,..." --date YYYY-MM-DD`.
- [ ] Fails fast with a clear error if any team has 0 prior games or if feature columns mismatch `manifest.json`.
- [ ] Outputs clean probabilities `p_q1_home_win .. p_q10_loser_25plus` in `(0, 1)` plus Parquet/CSV files.

**Verification:**
- [ ] Tests pass: `.venv/bin/pytest tests/test_predict.py -q`
- [ ] CLI check: `.venv/bin/python cli.py predict --date 2026-11-27 --matchups "LAL@BOS,OKC@DEN"` runs cleanly and saves outputs.

**Dependencies:** Task 6

**Files likely touched:**
- `src/models/predict.py`
- `cli.py`
- `tests/test_predict.py`

**Estimated scope:** Medium (3 files)

---

### Task 8 (Step 5): Add optional live market-odds blend, E2E test, and `README.md` runbook
**Description:**
- Add optional log-odds market blending for `Q1` in `predict.py` (`--market-weight 0.0` default; blends `p_q1_model` with `p_fair_home` in logit space when `upcoming_slate.parquet` provides market odds, logging both `p_q1_model` and `p_q1_final`).
- Add a fast (< 5s) end-to-end integration test (`tests/test_e2e_modeling.py`) running `build_historical_last10_features -> train_and_save -> load_model_bundle -> predict` on synthetic multi-season data.
- Write a concise `README.md` documenting setup, `.env`, all CLI subcommands, and the daily prediction workflow (`update` → `upcoming` → `build-features` → `predict`).

**Acceptance criteria:**
- [ ] Log-odds market blend helper is unit-tested (`weight=0.0` preserves model prob, `1.0` equals market prob, `0.5` is exact logit midpoint).
- [ ] End-to-end test passes in < 5 seconds without network calls.
- [ ] `README.md` covers setup and all CLI subcommands accurately.

**Verification:**
- [ ] Tests pass: `.venv/bin/pytest -q` (entire suite green)
- [ ] Manual check: dry-run `verify` → `build-features` → `backtest` → `train` → `predict`.

**Dependencies:** Task 6, Task 7

**Files likely touched:**
- `src/models/predict.py`
- `tests/test_e2e_modeling.py`
- `README.md`

**Estimated scope:** Small (3 files)

---

### Checkpoint 4: Complete
- [ ] Entire `pytest` suite passes cleanly
- [ ] Full daily workflow verified end-to-end with calibrated Q1–Q10 probabilities
