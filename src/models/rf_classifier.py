import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier


class RFClassifier:
    """
    Random Forest classifier that operates on flattened sequence windows.

    Input sequences have shape (N, seq_len, input_dim) and are flattened to
    (N, seq_len * input_dim) before being passed to an sklearn RandomForest.
    This mirrors the role of LSTMClassifier / MambaClassifier in the pipeline,
    but uses a tree ensemble instead of a neural sequence model.
    """

    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        num_classes: int = 1,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        random_state: int = 42,
        n_jobs: int = -1,
        class_weight: str | None = "balanced",
    ):
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.num_classes = num_classes

        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=n_jobs,
            class_weight=class_weight,
        )

    @staticmethod
    def _flatten(X: np.ndarray) -> np.ndarray:
        if X.ndim == 3:
            return X.reshape(X.shape[0], -1)
        return X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RFClassifier":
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
    def load(cls, path: str) -> "RFClassifier":
        bundle = joblib.load(path)
        obj = cls.__new__(cls)
        obj.model = bundle["model"]
        obj.input_dim = bundle["input_dim"]
        obj.seq_len = bundle["seq_len"]
        obj.num_classes = bundle["num_classes"]
        return obj
