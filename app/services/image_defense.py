import io

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG"}
MAX_PIXELS = 25_000_000  # 25 megapixels
MAX_SIDE = 8000


class InvalidImageError(Exception):
    pass


class ImageTooLargeError(Exception):
    pass


def load_image_safely(
    data: bytes, max_pixels: int = MAX_PIXELS, max_side: int = MAX_SIDE
) -> Image.Image:
    """Decode untrusted bytes into a clean RGB image, or raise.

    Order matters: check format and size from the header BEFORE decoding pixels,
    so a decompression bomb never gets expanded in memory.
    """
    try:
        probe = Image.open(io.BytesIO(data))  # reads the header only
        fmt = probe.format
        width, height = probe.size
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError("image dimensions are too large") from exc
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise InvalidImageError("not a decodable image") from exc

    if fmt not in ALLOWED_FORMATS:
        raise InvalidImageError(f"format {fmt} is not allowed")
    if width * height > max_pixels or max(width, height) > max_side:
        raise ImageTooLargeError("image dimensions are too large")

    try:
        img = Image.open(io.BytesIO(data))
        img.load()  # full decode; raises on truncated or corrupt data
    except Image.DecompressionBombError as exc:
        raise ImageTooLargeError("image dimensions are too large") from exc
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise InvalidImageError("corrupt or truncated image") from exc

    img = ImageOps.exif_transpose(img)  # apply rotation, then metadata gets dropped
    img = img.convert("RGB")
    # Rebuild from raw pixels so no EXIF, ICC profile, comments or other
    # embedded data from the original file can survive.
    return Image.frombytes("RGB", img.size, img.tobytes())