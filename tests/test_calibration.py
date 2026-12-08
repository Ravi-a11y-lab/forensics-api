import math
import random

import pytest

from app.ml.calibration import (
    PlattScaler,
    expected_calibration_error,
    fit_platt,
    log_loss,
    sigmoid,
)


def synthetic(a: float, b: float, n: int = 6000, spread: float = 6.0, seed: int = 0):
    """Logits spread over [-spread, spread]; labels drawn from sigmoid(a*x + b)."""
    rng = random.Random(seed)
    logits = [rng.uniform(-spread, spread) for _ in range(n)]
    labels = [1 if rng.random() < sigmoid(a * x + b) else 0 for x in logits]
    return logits, labels


def test_sigmoid_is_stable_at_extremes():
    assert sigmoid(0) == 0.5
    assert sigmoid(1000) == 1.0
    assert sigmoid(-1000) == 0.0


def test_scaler_is_monotonic():
    s = PlattScaler(a=2.0, b=-1.0)
    values = [s.predict(x) for x in range(-5, 6)]
    assert values == sorted(values)


def test_fit_recovers_known_parameters():
    logits, labels = synthetic(a=1.5, b=-0.5)
    s = fit_platt(logits, labels)
    assert s.a == pytest.approx(1.5, abs=0.2)
    assert s.b == pytest.approx(-0.5, abs=0.2)


def test_overconfident_scores_get_calibrated():
    # the raw logits are too extreme: the true relationship is a = 0.4
    logits, labels = synthetic(a=0.4, b=0.0, spread=10.0)
    raw = [sigmoid(x) for x in logits]
    scaler = fit_platt(logits, labels)
    fitted = [scaler.predict(x) for x in logits]
    assert scaler.a < 0.6
    assert expected_calibration_error(fitted, labels) < expected_calibration_error(raw, labels)
    assert expected_calibration_error(fitted, labels) < 0.03
    assert log_loss(fitted, labels) < log_loss(raw, labels)


def test_perfectly_separable_data_stays_finite():
    s = fit_platt([-5, -4, 4, 5], [0, 0, 1, 1])
    assert math.isfinite(s.a) and math.isfinite(s.b)
    assert 0.0 < s.predict(-5) < 0.5 < s.predict(5) < 1.0


def test_ece_is_zero_when_probabilities_match_outcomes():
    assert expected_calibration_error([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1]) == 0.0


def test_ece_known_value():
    # ten predictions of 0.9 of which only half are positive: gap is 0.4
    assert expected_calibration_error([0.9] * 10, [1] * 5 + [0] * 5) == pytest.approx(0.4)


def test_ece_accepts_probability_exactly_one():
    assert expected_calibration_error([1.0, 1.0], [1, 1]) == 0.0


def test_log_loss_known_values():
    assert log_loss([0.5, 0.5], [0, 1]) == pytest.approx(math.log(2))
    assert log_loss([0.999999, 0.000001], [1, 0]) < 1e-5


@pytest.mark.parametrize(
    "logits,labels",
    [
        ([], []),
        ([1.0, 2.0], [1]),
        ([1.0, 2.0], [1, 2]),
        ([1.0, 2.0], [1, 1]),
        ([float("nan"), 1.0], [0, 1]),
        ([float("inf"), 1.0], [0, 1]),
    ],
)
def test_invalid_inputs_rejected(logits, labels):
    with pytest.raises(ValueError):
        fit_platt(logits, labels)


def test_ece_rejects_out_of_range_probability():
    with pytest.raises(ValueError):
        expected_calibration_error([1.2], [1])