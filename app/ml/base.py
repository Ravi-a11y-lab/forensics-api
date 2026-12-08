from typing import Protocol

from PIL import Image


class ImageDetector(Protocol):
    """Anything that can score an image for synthetic-media artifacts."""

    name: str

    def predict(self, img: Image.Image) -> float:
        """Return a calibrated probability in [0, 1] that the image is fake."""
        ...