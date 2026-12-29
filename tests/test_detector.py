"""The centroid detector on synthetic hidden states with a known mean shift."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from confidence_manifold.detector import CentroidDetector


def make_states(n: int, shift: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    X = rng.normal(size=(n, 64))
    X[:, :4] += shift * y[:, None]
    return X, y


def test_finds_a_mean_shift():
    X, y = make_states(400, shift=1.5)
    detector = CentroidDetector().fit(X[:200], y[:200])
    assert roc_auc_score(y[200:], detector.decision_function(X[200:])) > 0.9
    assert detector.transform(X).shape == (400, 8)


def test_is_at_chance_without_a_shift():
    X, y = make_states(2000, shift=0.0)
    detector = CentroidDetector().fit(X[:200], y[:200])
    assert abs(roc_auc_score(y[200:], detector.decision_function(X[200:])) - 0.5) < 0.05


def test_higher_score_means_correct():
    X, y = make_states(400, shift=1.5)
    detector = CentroidDetector().fit(X, y)
    scores = detector.decision_function(X)
    assert scores[y == 1].mean() > scores[y == 0].mean()
    assert np.array_equal(detector.predict(X), (scores > 0).astype(int))


def test_few_labels_reduce_the_dimension():
    X, y = make_states(6, shift=1.5)
    assert CentroidDetector(n_components=8).fit(X, y).transform(X).shape == (6, 5)


def test_needs_both_classes():
    X, y = make_states(20, shift=1.5)
    with pytest.raises(ValueError):
        CentroidDetector().fit(X, np.ones_like(y))
