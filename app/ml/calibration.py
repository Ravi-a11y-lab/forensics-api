import math
from collections.abc import Sequence
from dataclasses import dataclass


def sigmoid(x: float) -> float:
    """Numerically stable logistic function."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _softplus(z: float) -> float:
    return max(z, 0.0) + math.log1p(math.exp(-abs(z)))


def _check(values: Sequence[float], labels: Sequence[int]) -> None:
    if not values or len(values) != len(labels):
        raise ValueError("values and labels must be non-empty and the same length")
    if any(y not in (0, 1) for y in labels):
        raise ValueError("labels must be 0 or 1")
    if any(not math.isfinite(v) for v in values):
        raise ValueError("values must be finite numbers")
    if len(set(labels)) < 2:
        raise ValueError("need both classes to calibrate")


@dataclass(frozen=True)
class PlattScaler:
    """Maps a raw model score (logit) to a probability: sigmoid(a * logit + b)."""

    a: float
    b: float

    def predict(self, logit: float) -> float:
        return sigmoid(self.a * logit + self.b)


def fit_platt(
    logits: Sequence[float], labels: Sequence[int], max_iter: int = 100
) -> PlattScaler:
    """Fit Platt scaling by Newton's method with backtracking.

    Targets are slightly softened (Platt's correction) so perfectly separable
    data cannot push the parameters to infinity.
    """
    _check(logits, labels)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    hi = (n_pos + 1) / (n_pos + 2)
    lo = 1 / (n_neg + 2)
    t = [hi if y == 1 else lo for y in labels]

    def loss(a: float, b: float) -> float:
        return sum(_softplus(a * x + b) - ti * (a * x + b) for x, ti in zip(logits, t))

    a, b = 0.0, math.log((n_pos + 1) / (n_neg + 1))
    for _ in range(max_iter):
        g_a = g_b = h_aa = h_ab = h_bb = 0.0
        for x, ti in zip(logits, t):
            p = sigmoid(a * x + b)
            w = p * (1 - p)
            g_a += (p - ti) * x
            g_b += p - ti
            h_aa += w * x * x
            h_ab += w * x
            h_bb += w
        h_aa += 1e-12
        h_bb += 1e-12
        det = h_aa * h_bb - h_ab * h_ab
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det

        current = loss(a, b)
        step = 1.0
        while step > 1e-10 and loss(a - step * da, b - step * db) > current:
            step /= 2
        a -= step * da
        b -= step * db
        if step * max(abs(da), abs(db)) < 1e-9:
            break
    return PlattScaler(a, b)


def log_loss(probs: Sequence[float], labels: Sequence[int], eps: float = 1e-12) -> float:
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must be non-empty and the same length")
    total = 0.0
    for p, y in zip(probs, labels):
        p = min(max(p, eps), 1 - eps)
        total -= math.log(p) if y == 1 else math.log(1 - p)
    return total / len(probs)


def expected_calibration_error(
    probs: Sequence[float], labels: Sequence[int], bins: int = 10
) -> float:
    """Average gap between predicted probability and observed fake rate,
    weighted by how many samples fall in each probability bin."""
    if not probs or len(probs) != len(labels):
        raise ValueError("probs and labels must be non-empty and the same length")
    if any(not (0.0 <= p <= 1.0) for p in probs):
        raise ValueError("probs must be within [0, 1]")
    if any(y not in (0, 1) for y in labels):
        raise ValueError("labels must be 0 or 1")
    sums = [0.0] * bins
    positives = [0] * bins
    counts = [0] * bins
    for p, y in zip(probs, labels):
        i = min(int(p * bins), bins - 1)  # p == 1.0 belongs to the last bin
        sums[i] += p
        positives[i] += y
        counts[i] += 1
    n = len(probs)
    return sum(
        counts[i] / n * abs(sums[i] / counts[i] - positives[i] / counts[i])
        for i in range(bins)
        if counts[i]
    )