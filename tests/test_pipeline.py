import hashlib
import io
import random

import pytest
from PIL import Image

from app.schemas.analysis import AnalysisResult
from app.services import pipeline
from app.services.image_defense import ImageTooLargeError
from app.services.pipeline import IntegrityError, analyze_file
from app.workers.tasks import analyze


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 30, 200)).save(buf, "PNG")
    return buf.getvalue()


def stored(tmp_path, data: bytes):
    path = tmp_path / "upload"
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def test_valid_image_reaches_placeholder_model(tmp_path):
    path, sha = stored(tmp_path, png_bytes())
    out = analyze_file(path, sha, "image/png", rng=random.Random(1))
    assert out.risk_tier == "review"
    assert out.reason_codes == ["model_not_implemented"]


def test_undecodable_image_goes_to_review(tmp_path):
    path, sha = stored(tmp_path, b"\xff\xd8\xff\xe0 broken")
    out = analyze_file(path, sha, "image/jpeg")
    assert out.reason_codes == ["invalid_image"]


def test_oversized_image_goes_to_review(tmp_path, monkeypatch):
    def too_big(data):
        raise ImageTooLargeError("big")

    monkeypatch.setattr(pipeline, "load_image_safely", too_big)
    path, sha = stored(tmp_path, png_bytes())
    assert analyze_file(path, sha, "image/png").reason_codes == ["image_too_large"]


def test_hash_mismatch_raises(tmp_path):
    path, _ = stored(tmp_path, png_bytes())
    with pytest.raises(IntegrityError):
        analyze_file(path, "0" * 64, "image/png")


def test_audio_is_routed_separately(tmp_path):
    path, sha = stored(tmp_path, b"RIFF\x00\x00\x00\x00WAVEfmt ")
    out = analyze_file(path, sha, "audio/wav")
    assert out.reason_codes == ["audio_model_not_implemented"]


def test_defense_is_applied_to_decoded_image(tmp_path, monkeypatch):
    seen = []

    def spy(img, rng=None):
        seen.append(img)
        return img, "params"

    monkeypatch.setattr(pipeline, "defend_image", spy)
    path, sha = stored(tmp_path, png_bytes())
    analyze_file(path, sha, "image/png")
    assert len(seen) == 1
    assert seen[0].mode == "RGB"


def test_task_returns_schema_valid_result_and_deletes_file(tmp_path):
    path, sha = stored(tmp_path, png_bytes())
    result = analyze.run("job1", str(path), sha, "image/png")
    AnalysisResult(**result)  # must match the API schema
    assert not path.exists()


def test_task_keeps_file_when_integrity_fails(tmp_path):
    path, _ = stored(tmp_path, png_bytes())
    with pytest.raises(IntegrityError):
        analyze.run("job1", str(path), "0" * 64, "image/png")
    assert path.exists()