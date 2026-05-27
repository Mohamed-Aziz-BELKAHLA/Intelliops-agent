import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest

MODEL_PATH = Path(__file__).parent.parent / "data" / "processed" / "anomaly_model.joblib"


class AnomalyDetector:
    def __init__(self, contamination: float = 0.05, n_estimators: int = 100):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self._model: IsolationForest | None = None

    @property
    def model(self) -> IsolationForest:
        if self._model is None:
            if MODEL_PATH.exists():
                self._model = joblib.load(MODEL_PATH)
            else:
                self._model = IsolationForest(
                    contamination=self.contamination,
                    n_estimators=self.n_estimators,
                    random_state=42,
                )
        return self._model

    def fit(self, df: pd.DataFrame, value_col: str = "value") -> "AnomalyDetector":
        X = df[[value_col]].values
        self.model.fit(X)
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, MODEL_PATH)
        return self

    def detect(self, df: pd.DataFrame, value_col: str = "value") -> pd.DataFrame:
        X = df[[value_col]].values
        preds = self.model.predict(X)
        scores = self.model.score_samples(X)
        result = df.copy()
        result["anomaly"] = (preds == -1).astype(int)
        result["anomaly_score"] = scores
        return result

    def fit_detect(self, df: pd.DataFrame, value_col: str = "value") -> pd.DataFrame:
        self.fit(df, value_col)
        return self.detect(df, value_col)
