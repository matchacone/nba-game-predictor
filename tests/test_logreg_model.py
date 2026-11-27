"""Practice test suite for YOUR Logistic Regression model in `src/models/logreg_model.py`.

Run this file as you build `TargetLogRegModel`:
  .venv/bin/pytest tests/test_logreg_model.py -v

Once all tests here pass, your model is ready for:
  .venv/bin/python cli.py backtest
  .venv/bin/python cli.py train
  .venv/bin/python cli.py predict --date 2026-11-27 --matchups "LAL@BOS,OKC@DEN"
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.models.logreg_model import TargetLogRegModel


def _make_separable_df(n: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    logits = 2.0 * x1 - 1.5 * x2
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0.0, 1.0, size=n) < probs).astype(int)
    df = pd.DataFrame({"f1": x1, "f2": x2, "y_target": y})
    # Sprinkle a few NaNs to verify SimpleImputer handles them cleanly
    df.loc[[0, 5, 10], "f1"] = np.nan
    return df


def test_build_pipeline_returns_sklearn_pipeline():
    model = TargetLogRegModel("y_target", ["f1", "f2"], c_reg=0.5)
    pipe = model.build_pipeline()
    assert isinstance(pipe, Pipeline)


def test_predict_before_fit_raises():
    df = _make_separable_df(20)
    model = TargetLogRegModel("y_target", ["f1", "f2"])
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict_proba(df)


def test_fit_and_predict_proba_learns_signal():
    df = _make_separable_df(300)
    train_df = df.iloc[:240].copy()
    val_df = df.iloc[240:].copy()

    model = TargetLogRegModel("y_target", ["f1", "f2"], c_reg=0.5)
    fitted = model.fit(train_df)
    assert fitted is model

    probs = model.predict_proba(val_df)
    assert isinstance(probs, np.ndarray)
    assert probs.shape == (len(val_df),)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 1e-6) & (probs <= 1.0 - 1e-6))

    # On strongly separable synthetic data, accuracy should easily exceed 75%
    acc = ((probs >= 0.5).astype(int) == val_df["y_target"].to_numpy()).mean()
    assert acc > 0.75
