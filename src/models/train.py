"""Backtesting, final model training, and versioned artifact persistence."""

from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd

from config import (
    DEFAULT_RECENT_WINDOW,
    FEATURES_LAST10_PATH,
    MODELS_DIR,
    TARGET_LABEL_COLUMNS,
)
from src.features.last10 import FEATURE_COLUMNS
from src.models.logreg_model import TargetLogRegModel
from src.models.pipeline import MultiTargetModelPipeline
from src.models.registry import DEFAULT_LOGREG_C, TARGET_FEATURE_GROUPS, target_to_prob_col
from src.models.validation import (
    DEFAULT_CV_SEASONS,
    HOLDOUT_SEASON,
    add_mean_summary_row,
    evaluate_predictions,
    get_expanding_season_folds,
)

logger = logging.getLogger(__name__)


def run_backtest(
    *,
    features_path: Path = FEATURES_LAST10_PATH,
    val_seasons: tuple[str, ...] = DEFAULT_CV_SEASONS,
    include_holdout: bool = True,
    holdout_season: str = HOLDOUT_SEASON,
    output_dir: Path = MODELS_DIR,
    model_factory: Callable[..., Any] = TargetLogRegModel,
    c_by_target: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run expanding-window seasonal CV + optional holdout evaluation across Q1–Q10."""
    if not features_path.exists():
        raise FileNotFoundError(
            f"Feature table missing: {features_path}. Run `python cli.py build-features` first."
        )

    df = pd.read_parquet(features_path)
    folds = get_expanding_season_folds(
        df,
        val_seasons=val_seasons,
        include_holdout=include_holdout,
        holdout_season=holdout_season,
    )
    if not folds:
        raise ValueError("No valid expanding-window CV folds could be constructed.")

    oof_frames: list[pd.DataFrame] = []
    per_season_rows: list[dict[str, Any]] = []

    for fold in folds:
        split_kind = "holdout" if fold.val_season == holdout_season else "cv"
        logger.info(
            "Evaluating %s fold %s (train=%d games, val=%d games)...",
            split_kind,
            fold.val_season,
            len(fold.train_df),
            len(fold.val_df),
        )
        pipe = MultiTargetModelPipeline(
            model_factory=model_factory,
            c_by_target=c_by_target,
        )
        pipe.fit(fold.train_df)
        prob_df = pipe.predict_proba(fold.val_df)

        fold_out = fold.val_df[
            ["game_key", "season", "season_type", "game_date_et", "home_team", "away_team"]
            + TARGET_LABEL_COLUMNS
        ].copy()
        fold_out["split"] = split_kind

        for target in TARGET_LABEL_COLUMNS:
            pcol = target_to_prob_col(target)
            bcol = f"base_{pcol}"
            base_rate = float(fold.train_df[target].mean())
            fold_out[pcol] = prob_df[pcol].to_numpy()
            fold_out[bcol] = base_rate

            m = evaluate_predictions(fold.val_df[target], prob_df[pcol], base_rate)
            per_season_rows.append(
                {
                    "split": split_kind,
                    "season": fold.val_season,
                    "target": target,
                    **m,
                }
            )
        oof_frames.append(fold_out)

    oof_df = pd.concat(oof_frames, ignore_index=True)
    per_season_df = pd.DataFrame(per_season_rows)

    # Aggregate CV-only folds (excluding holdout) + separate holdout summary
    def _summarize_subset(sub_oof: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for target in TARGET_LABEL_COLUMNS:
            pcol = target_to_prob_col(target)
            bcol = f"base_{pcol}"
            m = evaluate_predictions(sub_oof[target], sub_oof[pcol], sub_oof[bcol])
            rows.append({"target": target, **m})
        return add_mean_summary_row(pd.DataFrame(rows))

    cv_oof = oof_df[oof_df["split"] == "cv"]
    holdout_oof = oof_df[oof_df["split"] == "holdout"]

    cv_summary = _summarize_subset(cv_oof) if not cv_oof.empty else pd.DataFrame()
    holdout_summary = _summarize_subset(holdout_oof) if not holdout_oof.empty else pd.DataFrame()

    # Persist artifacts
    output_dir.mkdir(parents=True, exist_ok=True)
    oof_path = output_dir / "oof_predictions.parquet"
    report_path = output_dir / "backtest_report.json"

    tmp_oof = oof_path.with_suffix(".parquet.tmp")
    oof_df.to_parquet(tmp_oof, index=False, engine="pyarrow")
    tmp_oof.replace(oof_path)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features_path": str(features_path),
        "cv_seasons": [f.val_season for f in folds if f.val_season != holdout_season],
        "holdout_season": holdout_season if not holdout_oof.empty else None,
        "cv_summary": cv_summary.to_dict(orient="records"),
        "holdout_summary": holdout_summary.to_dict(orient="records"),
        "per_season": per_season_df.to_dict(orient="records"),
    }
    tmp_rep = report_path.with_suffix(".json.tmp")
    tmp_rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp_rep.replace(report_path)

    logger.info("Saved backtest report -> %s and OOF predictions -> %s", report_path, oof_path)
    return {
        "cv_summary": cv_summary,
        "holdout_summary": holdout_summary,
        "per_season": per_season_df,
        "oof_df": oof_df,
        "report_path": report_path,
        "oof_path": oof_path,
    }


def train_and_save(
    *,
    features_path: Path = FEATURES_LAST10_PATH,
    window: int = DEFAULT_RECENT_WINDOW,
    cutoff_date: str | None = None,
    output_root: Path = MODELS_DIR,
    model_factory: Callable[..., Any] = TargetLogRegModel,
    c_by_target: dict[str, float] | None = None,
) -> tuple[MultiTargetModelPipeline, dict[str, Any], Path]:
    """Fit the final Q1–Q10 pipeline on all completed games and save versioned bundle."""
    if not features_path.exists():
        raise FileNotFoundError(
            f"Feature table missing: {features_path}. Run `python cli.py build-features` first."
        )

    df = pd.read_parquet(features_path)
    train_df = df[df["has_full_window"]].copy() if "has_full_window" in df.columns else df.copy()
    if cutoff_date:
        train_df = train_df[train_df["game_date_et"] <= cutoff_date].copy()
    if train_df.empty:
        raise ValueError("No training rows available after filtering.")

    train_df = train_df.sort_values(["game_date_et", "game_key"], kind="mergesort").reset_index(
        drop=True
    )

    c_cfg = dict(DEFAULT_LOGREG_C) if c_by_target is None else dict(c_by_target)
    pipeline = MultiTargetModelPipeline(
        model_factory=model_factory,
        c_by_target=c_cfg,
    )
    pipeline.fit(train_df)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / "artifacts" / timestamp
    latest_dir = output_root / "latest"
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_class": getattr(model_factory, "__name__", str(model_factory)),
        "window": int(window),
        "n_train_games": int(len(train_df)),
        "min_game_date_et": str(train_df["game_date_et"].min()),
        "max_game_date_et": str(train_df["game_date_et"].max()),
        "seasons": sorted(train_df["season"].astype(str).unique().tolist()),
        "feature_columns": list(FEATURE_COLUMNS),
        "target_feature_groups": {k: list(v) for k, v in TARGET_FEATURE_GROUPS.items()},
        "c_by_target": c_cfg,
        "targets": list(TARGET_LABEL_COLUMNS),
    }

    bundle_path = run_dir / "bundle.joblib"
    manifest_path = run_dir / "manifest.json"
    joblib.dump(pipeline, bundle_path)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Mirror atomically into models/latest/
    tmp_latest = output_root / ".latest_tmp"
    if tmp_latest.exists():
        shutil.rmtree(tmp_latest)
    shutil.copytree(run_dir, tmp_latest)
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    tmp_latest.replace(latest_dir)

    logger.info(
        "Trained & saved Q1–Q10 bundle on %d games (%s .. %s) -> %s",
        len(train_df),
        manifest["min_game_date_et"],
        manifest["max_game_date_et"],
        latest_dir,
    )
    return pipeline, manifest, latest_dir


def load_model_bundle(model_dir: Path = MODELS_DIR / "latest") -> tuple[MultiTargetModelPipeline, dict[str, Any]]:
    """Load a persisted `MultiTargetModelPipeline` and its `manifest.json`."""
    bundle_path = model_dir / "bundle.joblib"
    manifest_path = model_dir / "manifest.json"
    if not bundle_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(
            f"Saved model bundle not found in {model_dir}. Run `python cli.py train` first."
        )
    pipeline: MultiTargetModelPipeline = joblib.load(bundle_path)
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    return pipeline, manifest
