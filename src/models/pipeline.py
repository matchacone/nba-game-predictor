"""Two-stage multi-target orchestrator wrapping any per-target binary model.

Stage 1: Fits `y_q1_home_win` and the 7 other independent targets (`Q2..Q5, Q7..Q9`).
Stage 2: Fits `y_q6_both_lead_q4` and `y_q10_loser_25plus` using strictly chronological
         out-of-fold `p_q1_home_win` predictions during training (zero leakage) and
         live Stage-1 `p_q1_home_win` predictions during inference.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from config import TARGET_LABEL_COLUMNS
from src.models.logreg_model import TargetLogRegModel
from src.models.registry import (
    DEFAULT_LOGREG_C,
    STAGE1_TARGETS,
    STAGE2_TARGETS,
    add_q1_stack_features,
    get_target_features,
    target_to_prob_col,
)


def _generate_chronological_oof_q1(
    train_df: pd.DataFrame,
    q1_features: list[str],
    q1_c: float,
    model_factory: Callable[..., Any],
    n_blocks: int = 5,
) -> tuple[pd.Series, np.ndarray]:
    """Generate strictly chronological out-of-fold Q1 probabilities inside `train_df`.

    Splits chronologically sorted `train_df` into `n_blocks` contiguous time chunks.
    Block 0 has no prior training data (marked invalid for Stage-2 training).
    Each subsequent block k (1..n_blocks-1) is predicted by a Q1 model fit ONLY on
    blocks 0..k-1, guaranteeing zero temporal or in-sample leakage into Stage 2.
    """
    sorted_df = train_df.sort_values(["game_date_et", "game_key"], kind="mergesort").reset_index(
        drop=True
    )
    n = len(sorted_df)
    oof_p = np.full(n, np.nan, dtype=np.float64)
    valid_mask = np.zeros(n, dtype=bool)

    effective_blocks = min(n_blocks, max(2, n // 20))
    boundaries = np.linspace(0, n, effective_blocks + 1, dtype=int)

    for b in range(1, effective_blocks):
        tr_end = boundaries[b]
        va_start, va_end = boundaries[b], boundaries[b + 1]
        if tr_end < 10 or va_end <= va_start:
            continue
        inner_train = sorted_df.iloc[:tr_end]
        inner_val = sorted_df.iloc[va_start:va_end]
        if inner_train["y_q1_home_win"].nunique() < 2:
            continue

        q1_model = model_factory("y_q1_home_win", q1_features, c_reg=q1_c)
        q1_model.fit(inner_train)
        oof_p[va_start:va_end] = q1_model.predict_proba(inner_val)
        valid_mask[va_start:va_end] = True

    return pd.Series(oof_p, index=sorted_df.index), valid_mask


class MultiTargetModelPipeline:
    """Fits and predicts all 10 binary NBA targets (`y_q1` .. `y_q10`)."""

    def __init__(
        self,
        *,
        model_factory: Callable[..., Any] = TargetLogRegModel,
        feature_groups: dict[str, list[str]] | None = None,
        c_by_target: dict[str, float] | None = None,
        oof_blocks: int = 5,
    ) -> None:
        self.model_factory = model_factory
        self.feature_groups: dict[str, list[str]] = (
            {k: list(v) for k, v in feature_groups.items()}
            if feature_groups is not None
            else {t: get_target_features(t) for t in TARGET_LABEL_COLUMNS}
        )
        self.c_by_target: dict[str, float] = (
            dict(c_by_target) if c_by_target is not None else dict(DEFAULT_LOGREG_C)
        )
        self.oof_blocks = oof_blocks
        self.models: dict[str, Any] = {}
        self.is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> MultiTargetModelPipeline:
        """Fit Stage-1 models on all `train_df` and Stage-2 models on leak-free OOF `p_q1`."""
        ordered = train_df.sort_values(["game_date_et", "game_key"], kind="mergesort").reset_index(
            drop=True
        )
        self.models = {}

        # Stage 1: fit Q1 and all independent targets on 100% of `train_df`
        for target in STAGE1_TARGETS:
            feats = self.feature_groups[target]
            c_reg = self.c_by_target.get(target, 0.2)
            model = self.model_factory(target, feats, c_reg=c_reg)
            model.fit(ordered)
            self.models[target] = model

        # Generate strictly chronological OOF Q1 probabilities for Stage-2 training
        q1_feats = self.feature_groups["y_q1_home_win"]
        q1_c = self.c_by_target.get("y_q1_home_win", 0.2)
        oof_p_q1, valid_mask = _generate_chronological_oof_q1(
            ordered,
            q1_feats,
            q1_c,
            self.model_factory,
            n_blocks=self.oof_blocks,
        )

        # Fallback only for tiny synthetic datasets where inner blocks couldn't fit
        if not valid_mask.any():
            base_rate = float(ordered["y_q1_home_win"].mean())
            stage2_train = add_q1_stack_features(ordered, np.full(len(ordered), base_rate))
        else:
            stage2_train = add_q1_stack_features(
                ordered.loc[valid_mask].reset_index(drop=True),
                oof_p_q1.loc[valid_mask].to_numpy(),
            )

        # Stage 2: fit Q6 and Q10 using leak-free OOF Q1 stack features
        for target in STAGE2_TARGETS:
            feats = self.feature_groups[target]
            c_reg = self.c_by_target.get(target, 0.2)
            model = self.model_factory(target, feats, c_reg=c_reg)
            model.fit(stage2_train)
            self.models[target] = model

        self.is_fitted = True
        return self

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict calibrated probabilities `p_q1_home_win .. p_q10_loser_25plus` for `df`."""
        if not self.is_fitted:
            raise RuntimeError("MultiTargetModelPipeline is not fitted yet.")

        preds: dict[str, np.ndarray] = {}

        # Stage 1 predictions
        for target in STAGE1_TARGETS:
            probs = np.asarray(self.models[target].predict_proba(df), dtype=np.float64)
            preds[target_to_prob_col(target)] = np.clip(probs, 1e-6, 1.0 - 1e-6)

        # Stage 2 predictions using live Stage-1 Q1 probabilities
        df_stage2 = add_q1_stack_features(df, preds[target_to_prob_col("y_q1_home_win")])
        for target in STAGE2_TARGETS:
            probs = np.asarray(self.models[target].predict_proba(df_stage2), dtype=np.float64)
            preds[target_to_prob_col(target)] = np.clip(probs, 1e-6, 1.0 - 1e-6)

        ordered_cols = [target_to_prob_col(t) for t in TARGET_LABEL_COLUMNS]
        return pd.DataFrame({c: preds[c] for c in ordered_cols}, index=df.index)
