import io
import random
from dataclasses import dataclass

from PIL import Image, ImageOps

RESAMPLERS = {
    "bicubic": Image.Resampling.BICUBIC,
    "bilinear": Image.Resampling.BILINEAR,
    "lanczos": Image.Resampling.LANCZOS,
}


@dataclass(frozen=True)
class DefenseParams:
    scale: float
    resampler: str
    jpeg_quality: int
    bits: int


def pick_params(rng: random.Random) -> DefenseParams:
    return DefenseParams(
        scale=rng.uniform(0.75, 0.95),
        resampler=rng.choice(sorted(RESAMPLERS)),
        jpeg_quality=rng.randint(70, 90),
        bits=rng.choice([6, 7]),
    )


def apply_defense(img: Image.Image, params: DefenseParams) -> Image.Image:
    """Down-resize, JPEG round trip, bit-depth reduction, resize back."""
    original = img.size
    small = (
        max(32, round(original[0] * params.scale)),
        max(32, round(original[1] * params.scale)),
    )
    resample = RESAMPLERS[params.resampler]

    out = img.resize(small, resample)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=params.jpeg_quality)
    buf.seek(0)
    out = Image.open(buf).convert("RGB")
    out = ImageOps.posterize(out, params.bits)
    return out.resize(original, resample)


def defend_image(
    img: Image.Image, rng: random.Random | None = None
) -> tuple[Image.Image, DefenseParams]:
    """Apply a freshly randomized defense. Production uses SystemRandom so an
    attacker cannot predict the parameters; tests pass a seeded Random."""
    if rng is None:
        rng = random.SystemRandom()
    params = pick_params(rng)
    return apply_defense(img, params), params