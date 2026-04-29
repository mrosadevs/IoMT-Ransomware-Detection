import numpy as np
import joblib
from xgboost import XGBClassifier


class XGBClassifierModel:
    """
    XGBoost gradient boosted tree classifier that operates on flattened
    sequence windows.

    Input sequences have shape (N, seq_len, input_dim) and are flattened to
    (N, seq_len * input_dim) before being passed to XGBoost. This mirrors the
    role of LSTMClassifier / MambaClassifier in the pipeline, but uses a
    boosted tree ensemble. Where Random Forest builds many trees in parallel
    and votes, XGBoost builds trees one after another, with each new tree
    fixing the mistakes of the previous one.
    """

    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        num_classes: int = 1,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.9,
        colsample_bytree: float = 0.9,
        random_state: int = 42,
        n_jobs: int = -1,
        tree_method: str = "hist",
    ):
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.num_classes = num_classes

        objective = "binary:logistic" if num_classes == 1 else "multi:softprob"

        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            objective=objective,
            num_class=num_classes if num_classes > 1 else None,
            random_state=random_state,
            n_jobs=n_jobs,
            tree_method=tree_method,
            eval_metric="mlogloss" if num_classes > 1 else "logloss",
        )

    @staticmethod
    def _flatten(X: np.ndarray) -> np.ndarray:
        if X.ndim == 3:
            return X.reshape(X.shape[0], -1)
        return X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "XGBClassifierModel":
        self.model.fit(self._flatten(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(self._flatten(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self._flatten(X))

    def attack_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Return P(attack) in [0, 1] for each input row.
        Binary (num_classes==1): probability of the positive class.
        Multi-class: 1 - P(normal class 0), matching the convention used in
        ablation.run_mamba for the sequence classifiers.
        """
        proba = self.predict_proba(X)
        if self.num_classes == 1 or proba.shape[1] == 2:
            return proba[:, 1]
        return 1.0 - proba[:, 0]

    def save(self, path: str) -> None:
        joblib.dump(
            {
                "model": self.model,
                "input_dim": self.input_dim,
                "seq_len": self.seq_len,
                "num_classes": self.num_classes,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "XGBClassifierModel":
        bundle = joblib.load(path)
        obj = cls.__new__(cls)
        obj.model = bundle["model"]
        obj.input_dim = bundle["input_dim"]
        obj.seq_len = bundle["seq_len"]
        obj.num_classes = bundle["num_classes"]
        return obj
