"""Site-calibrated anomaly detectors shared by the experiments (first tier of ICS-DER)."""

from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPRegressor


class AE:
    """Under-complete MLP autoencoder; anomaly score = mean squared reconstruction error.

    The per-feature squared error is an exact additive attribution of the score
    (used as the explanation of an alert)."""

    def __init__(self, seed):
        self.m = MLPRegressor(hidden_layer_sizes=(32, 8, 32), activation="relu", max_iter=200,
                              early_stopping=True, random_state=seed)

    def fit(self, X):
        self.m.fit(X, X)
        return self

    def errors(self, X) -> np.ndarray:
        return (self.m.predict(X) - X) ** 2

    def score(self, X) -> np.ndarray:
        return self.errors(X).mean(axis=1)
