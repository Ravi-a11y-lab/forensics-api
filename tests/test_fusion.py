import pytest

from app.services.fusion import (
    REASON_CODES,
    TIER_ORDER,
    Signals,
    Thresholds,
    decide,
)

GRID = [i / 20 for i in range(21)]  # 0.00, 0.05, ... 1.00


def test_low_risk_has_no_reasons():
    d = decide(Signals(image_fake_prob=0.05))
    assert d.risk_tier == "low"
    assert d.reason_codes == []


def test_threshold_boundaries():
    assert decide(Signals(image_fake_prob=0.19)).risk_tier == "low"
    assert decide(Signals(image_fake_prob=0.20)).risk_tier == "medium"
    assert decide(Signals(image_fake_prob=0.50)).risk_tier == "review"
    assert decide(Signals(image_fake_prob=0.80)).risk_tier == "high"


def test_strongest_signal_wins():
    d = decide(Signals(image_fake_prob=0.1, audio_fake_prob=0.9))
    assert d.risk_tier == "high"
    assert d.reason_codes == ["audio_fake_high"]


def test_no_signal_goes_to_review():
    d = decide(Signals())
    assert d.risk_tier == "review"
    assert d.reason_codes == ["no_signal"]


def test_face_mismatch_escalates_to_high():
    d = decide(Signals(image_fake_prob=0.05, face_similarity=0.1))
    assert d.risk_tier == "high"
    assert d.reason_codes == ["face_mismatch"]


def test_failed_liveness_escalates_to_high():
    d = decide(Signals(image_fake_prob=0.05, liveness_score=0.2))
    assert d.risk_tier == "high"
    assert d.reason_codes == ["liveness_failed"]


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan")])
def test_out_of_range_probability_rejected(bad):
    with pytest.raises(ValueError):
        decide(Signals(image_fake_prob=bad))


def test_reason_codes_are_always_from_the_allowlist():
    for p in GRID:
        for a in [None, *GRID]:
            d = decide(Signals(image_fake_prob=p, audio_fake_prob=a, face_similarity=p))
            assert set(d.reason_codes) <= REASON_CODES


def test_output_never_contains_numbers():
    for p in GRID:
        d = decide(Signals(image_fake_prob=p, audio_fake_prob=p, liveness_score=p))
        assert d.risk_tier in TIER_ORDER
        assert all(not any(ch.isdigit() for ch in r) for r in d.reason_codes)


def test_higher_fake_probability_never_lowers_the_tier():
    tiers = [TIER_ORDER.index(decide(Signals(image_fake_prob=p)).risk_tier) for p in GRID]
    assert tiers == sorted(tiers)


def test_custom_thresholds_are_respected():
    strict = Thresholds(low=0.05, medium=0.10, high=0.20)
    assert decide(Signals(image_fake_prob=0.25), strict).risk_tier == "high"
    assert decide(Signals(image_fake_prob=0.25)).risk_tier == "medium"