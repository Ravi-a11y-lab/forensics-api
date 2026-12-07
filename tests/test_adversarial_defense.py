import os
import random

from PIL import Image

from app.services.adversarial_defense import (
    RESAMPLERS,
    apply_defense,
    defend_image,
    pick_params,
)


def noise_image(size=(64, 64)) -> Image.Image:
    return Image.frombytes("RGB", size, os.urandom(size[0] * size[1] * 3))


def roughness(img: Image.Image) -> float:
    """Mean absolute difference between neighbouring pixels: high for noise."""
    px = list(img.convert("L").getdata())
    return sum(abs(a - b) for a, b in zip(px, px[1:])) / (len(px) - 1)


def test_output_keeps_size_and_mode():
    img = Image.new("RGB", (80, 48), (10, 200, 30))
    out, _ = defend_image(img, random.Random(1))
    assert out.size == (80, 48)
    assert out.mode == "RGB"


def test_same_seed_gives_identical_output():
    img = noise_image()
    a, pa = defend_image(img, random.Random(42))
    b, pb = defend_image(img, random.Random(42))
    assert pa == pb
    assert a.tobytes() == b.tobytes()


def test_different_seeds_give_different_params():
    params = {pick_params(random.Random(s)) for s in range(20)}
    assert len(params) > 10


def test_params_stay_in_documented_ranges():
    for seed in range(200):
        p = pick_params(random.Random(seed))
        assert 0.75 <= p.scale <= 0.95
        assert 70 <= p.jpeg_quality <= 90
        assert p.bits in (6, 7)
        assert p.resampler in RESAMPLERS


def test_defense_removes_high_frequency_noise():
    img = noise_image()
    out, _ = defend_image(img, random.Random(7))
    assert roughness(out) < roughness(img) * 0.5


def test_system_random_default_works():
    out, params = defend_image(Image.new("RGB", (64, 64), (5, 5, 5)))
    assert out.size == (64, 64)
    assert params.bits in (6, 7)