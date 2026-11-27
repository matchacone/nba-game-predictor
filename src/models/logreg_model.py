from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class TargetLogRegModel:

    def __init__(
        self,
        target_col: str,
        feature_cols: list[str],
        *,
        c_reg: float = 0.2,
    ) -> None:
        self.target_col = target_col
        self.feature_cols = list(feature_cols)
        self.c_reg = float(c_reg)
        self.pipeline: Pipeline | None = None

    def build_pipeline(self) -> Pipeline:
        return Pipeline(steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=self.c_reg, max_iter=1000)),
        ])

    def fit(self, train_df: pd.DataFrame) -> TargetLogRegModel:
        x = train_df[self.feature_cols]
        y = train_df[self.target_col].to_numpy(dtype=int)
        self.pipeline = self.build_pipeline()
        self.pipeline.fit(x, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted yet.")
        x = df[self.feature_cols]
        probs = self.pipeline.predict_proba(x)[:, 1]
        return np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)


    def get_coefficients(self) -> pd.Series:
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted yet.")
        coefs = self.pipeline.named_steps["clf"].coef_[0]
        return pd.Series(coefs, index=self.feature_cols).sort_values(key=np.abs, ascending=False)
