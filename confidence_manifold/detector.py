"""The two-centroid correctness detector of the paper, as a scikit-learn classifier."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler


class CentroidDetector(ClassifierMixin, BaseEstimator):
    """
    Detect correct answers by the nearer of two class means.

    Hidden states are standardized and projected to a few supervised (PLS)
    dimensions. The score is the distance to the mean of the incorrect answers
    minus the distance to the mean of the correct ones, so a higher score means
    the answer is more likely correct.

    Args:
        n_components: PLS dimensions (2 to 8 were best for every model in the paper)
    """

    def __init__(self, n_components: int = 8):
        self.n_components = n_components

    def fit(self, X: Float[np.ndarray, "n dim"], y: np.ndarray) -> CentroidDetector:
        """Fit on last-token hidden states of one layer and labels (1=correct, 0=incorrect)."""
        X, y = np.asarray(X), np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        if self.classes_.tolist() != [0, 1]:
            raise ValueError("y must contain both classes: 1 for correct answers, 0 for incorrect ones")

        self.scaler_ = StandardScaler().fit(X)
        dim = min(self.n_components, len(y) - 1, X.shape[1])
        self.pls_ = PLSRegression(n_components=dim).fit(self.scaler_.transform(X), y.astype(float))

        Z = self.transform(X)
        self.centroids_ = np.stack([Z[y == c].mean(axis=0) for c in self.classes_])
        return self

    def transform(self, X: Float[np.ndarray, "n dim"]) -> Float[np.ndarray, "n k"]:
        """Project hidden states into the discriminative subspace."""
        return self.pls_.transform(self.scaler_.transform(np.asarray(X)))

    def decision_function(self, X: Float[np.ndarray, "n dim"]) -> Float[np.ndarray, "n"]:
        """Correctness score, higher for answers that are more likely correct."""
        Z = self.transform(X)
        dist_incorrect, dist_correct = (np.linalg.norm(Z - mu, axis=1) for mu in self.centroids_)
        return dist_incorrect - dist_correct

    def predict(self, X: Float[np.ndarray, "n dim"]) -> np.ndarray:
        """1 when the hidden state is nearer to the correct mean, else 0."""
        return (self.decision_function(X) > 0).astype(int)
