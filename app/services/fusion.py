from dataclasses import asdict, dataclass

TIER_ORDER = ["low", "medium", "review", "high"]

REASON_CODES = frozenset(
    {
        "image_fake_high",
        "image_fake_uncertain",
        "audio_fake_high",
        "audio_fake_uncertain",
        "face_mismatch",
        "liveness_failed",
        "no_signal",
        "invalid_image",
        "image_too_large",
    }
)


@dataclass(frozen=True)
class Thresholds:
    low: float = 0.20
    medium: float = 0.50
    high: float = 0.80
    face_match_min: float = 0.40
    liveness_min: float = 0.50


@dataclass(frozen=True)
class Signals:
    image_fake_prob: float | None = None
    audio_fake_prob: float | None = None
    face_similarity: float | None = None
    liveness_score: float | None = None


@dataclass(frozen=True)
class Decision:
    risk_tier: str
    reason_codes: list[str]


def _validate(signals: Signals) -> None:
    for name, value in asdict(signals).items():
        # written so that NaN also fails: every comparison with NaN is False
        if value is not None and not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be within [0, 1]")


def _tier_for(prob: float, t: Thresholds) -> str:
    if prob < t.low:
        return "low"
    if prob < t.medium:
        return "medium"
    if prob < t.high:
        return "review"
    return "high"


def _at_least(current: str, floor: str) -> str:
    return max(current, floor, key=TIER_ORDER.index)


def decide(signals: Signals, t: Thresholds = Thresholds()) -> Decision:
    """Fuse model signals into a coarse risk tier plus reason codes.

    The strongest fake signal wins (max rule): one confident detector is enough
    to escalate. Output never contains numbers, only a tier and fixed codes.
    """
    _validate(signals)
    reasons: list[str] = []

    fake_probs = [
        (name, prob)
        for name, prob in (
            ("image", signals.image_fake_prob),
            ("audio", signals.audio_fake_prob),
        )
        if prob is not None
    ]
    if fake_probs:
        tier = _tier_for(max(p for _, p in fake_probs), t)
        for name, prob in fake_probs:
            if prob >= t.high:
                reasons.append(f"{name}_fake_high")
            elif prob >= t.medium:
                reasons.append(f"{name}_fake_uncertain")
    else:
        tier = "review"
        reasons.append("no_signal")

    if signals.face_similarity is not None and signals.face_similarity < t.face_match_min:
        tier = _at_least(tier, "high")
        reasons.append("face_mismatch")
    if signals.liveness_score is not None and signals.liveness_score < t.liveness_min:
        tier = _at_least(tier, "high")
        reasons.append("liveness_failed")

    return Decision(tier, reasons)