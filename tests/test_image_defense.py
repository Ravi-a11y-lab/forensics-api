import io
import os

import pytest
from PIL import Image

from app.services.image_defense import (
    ImageTooLargeError,
    InvalidImageError,
    load_image_safely,
)


def encode(img: Image.Image, fmt: str, **kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **kwargs)
    return buf.getvalue()


def solid(size=(32, 32), color=(200, 10, 10)) -> Image.Image:
    return Image.new("RGB", size, color)


def test_valid_png_loads_as_rgb():
    out = load_image_safely(encode(solid(), "PNG"))
    assert out.mode == "RGB"
    assert out.size == (32, 32)


def test_valid_jpeg_loads():
    out = load_image_safely(encode(solid(), "JPEG"))
    assert out.size == (32, 32)


def test_rgba_is_converted_to_rgb():
    rgba = Image.new("RGBA", (16, 16), (1, 2, 3, 128))
    assert load_image_safely(encode(rgba, "PNG")).mode == "RGB"


def test_garbage_bytes_rejected():
    with pytest.raises(InvalidImageError):
        load_image_safely(b"\xff\xd8\xff\xe0 this is not really a jpeg")


def test_valid_image_in_disallowed_format_rejected():
    with pytest.raises(InvalidImageError):
        load_image_safely(encode(solid(), "GIF"))


def test_too_many_pixels_rejected():
    with pytest.raises(ImageTooLargeError):
        load_image_safely(encode(solid((32, 32)), "PNG"), max_pixels=100)


def test_truncated_image_rejected():
    noise = Image.frombytes("RGB", (64, 64), os.urandom(64 * 64 * 3))
    data = encode(noise, "JPEG", quality=95)
    with pytest.raises(InvalidImageError):
        load_image_safely(data[: len(data) // 2])


def test_metadata_is_stripped():
    exif = Image.Exif()
    exif[0x010E] = "secret description"  # ImageDescription
    data = encode(solid(), "JPEG", exif=exif.tobytes())
    assert len(Image.open(io.BytesIO(data)).getexif()) > 0  # sanity: it was there
    out = load_image_safely(data)
    assert len(out.getexif()) == 0
    assert out.info == {}


def test_exif_orientation_is_applied():
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    data = encode(solid((40, 20)), "JPEG", exif=exif.tobytes())
    assert load_image_safely(data).size == (20, 40)