import hashlib
import logging
import random
from dataclasses import dataclass
from pathlib import Path

from app.ml.base import ImageDetector
from app.services.adversarial_defense import defend_image
from app.services.fusion import Signals, decide
from app.services.image_defense import (
    ImageTooLargeError,
    InvalidImageError,
    load_image_safely,
)

logger = logging.getLogger(__name__)


class IntegrityError(Exception):
    pass


@dataclass(frozen=True)
class Outcome:
    risk_tier: str
    reason_codes: list[str]


def analyze_file(
    path: Path,
    expected_sha256: str,
    media_type: str,
    rng: random.Random | None = None,
    image_detector: ImageDetector | None = None,
) -> Outcome:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise IntegrityError("stored file does not match its upload hash")

    if media_type.startswith("audio/"):
        # No audio detector yet: no signal means human review, never "low".
        decision = decide(Signals())
        return Outcome(decision.risk_tier, decision.reason_codes)

    # A file we cannot safely decode is not a verdict on authenticity, so it
    # goes to a human reviewer with a reason code instead of crashing the job.
    try:
        img = load_image_safely(data)
    except InvalidImageError:
        return Outcome("review", ["invalid_image"])
    except ImageTooLargeError:
        return Outcome("review", ["image_too_large"])

    defended, params = defend_image(img, rng)
    logger.info("defense_applied %s", params)  # server-side only, never returned

    image_prob = image_detector.predict(defended) if image_detector else None
    decision = decide(Signals(image_fake_prob=image_prob))
    return Outcome(decision.risk_tier, decision.reason_codes)