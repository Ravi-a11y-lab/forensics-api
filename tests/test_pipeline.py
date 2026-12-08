import hashlib
import io
import random

import pytest
from PIL import Image

from app.schemas.analysis import AnalysisResult
from app.services import pipeline
from app.services.fusion import REASON_CODES
from app.services.image_defense import ImageTooLargeError
from app.services.pipeline import IntegrityError, analyze_file
from app.workers import tasks as tasks_module
from app.workers.tasks import analyze


class FixedDetector:
    name = "fixed"

    def __init__(self, prob: float):
        self.prob = prob
        self.seen = []

    def predict(self, img):
        self.seen.append(img)
        return self.prob


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 30, 200)).save(buf, "PNG")
    return buf.getvalue()


def stored(tmp_path, data: bytes):
    path = tmp_path / "upload"
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest()


def test_image_without_detector_goes_to_review_with_no_signal(tmp_path):
    path, sha = stored(tmp_path, png_bytes())
    out = analyze_file(path, sha, "image/png", rng=random.Random(1))
    assert out.risk_tier == "review"
    assert out.reason_codes == ["no_signal"]


def test_undecodable_image_goes_to_review(tmp_path):
    path, sha = stored(tmp_path, b"\xff\xd8\xff\xe0 broken")
    out = analyze_file(path, sha, "image/jpeg")
    assert out.reason_codes == ["invalid_image"]
    assert set(out.reason_codes) <= REASON_CODES


def test_oversized_image_goes_to_review(tmp_path, monkeypatch):
    def too_big(data):
        raise ImageTooLargeError("big")

    monkeypatch.setattr(pipeline, "load_image_safely", too_big)
    path, sha = stored(tmp_path, png_bytes())
    out = analyze_file(path, sha, "image/png")
    assert out.reason_codes == ["image_too_large"]
    assert set(out.reason_codes) <= REASON_CODES


def test_hash_mismatch_raises(tmp_path):
    path, _ = stored(tmp_path, png_bytes())
    with pytest.raises(IntegrityError):
        analyze_file(path, "0" * 64, "image/png")


def test_audio_without_detector_is_review_with_no_signal(tmp_path):
    path, sha = stored(tmp_path, b"RIFF\x00\x00\x00\x00WAVEfmt ")
    out = analyze_file(path, sha, "audio/wav")
    assert out.risk_tier == "review"
    assert out.reason_codes == ["no_signal"]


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


def test_low_probability_gives_low_tier(tmp_path):
    path, sha = stored(tmp_path, png_bytes())
    out = analyze_file(path, sha, "image/png", image_detector=FixedDetector(0.05))
    assert out.risk_tier == "low"
    assert out.reason_codes == []


def test_high_probability_gives_high_tier(tmp_path):
    path, sha = stored(tmp_path, png_bytes())
    out = analyze_file(path, sha, "image/png", image_detector=FixedDetector(0.95))
    assert out.risk_tier == "high"
    assert out.reason_codes == ["image_fake_high"]


def test_detector_sees_the_defended_image_not_the_original(tmp_path, monkeypatch):
    marker = Image.new("RGB", (7, 7))
    monkeypatch.setattr(pipeline, "defend_image", lambda img, rng=None: (marker, "p"))
    detector = FixedDetector(0.05)
    path, sha = stored(tmp_path, png_bytes())
    analyze_file(path, sha, "image/png", image_detector=detector)
    assert detector.seen == [marker]


def test_out_of_range_detector_output_fails_loudly(tmp_path):
    path, sha = stored(tmp_path, png_bytes())
    with pytest.raises(ValueError):
        analyze_file(path, sha, "image/png", image_detector=FixedDetector(1.7))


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


def test_task_keeps_file_when_detector_crashes(tmp_path, monkeypatch):
    class Broken:
        name = "broken"

        def predict(self, img):
            raise RuntimeError("model blew up")

    monkeypatch.setattr(tasks_module, "get_image_detector", lambda: Broken())
    path, sha = stored(tmp_path, png_bytes())
    with pytest.raises(RuntimeError):
        analyze.run("job1", str(path), sha, "image/png")
    assert path.exists()