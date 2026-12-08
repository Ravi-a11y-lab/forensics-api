from app.ml.base import ImageDetector


def get_image_detector() -> ImageDetector | None:
    """Return the loaded image detector, or None while no model is installed.

    None makes the pipeline report "no_signal" (human review), never "low".
    """
    return None