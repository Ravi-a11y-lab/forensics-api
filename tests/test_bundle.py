import hashlib
import json
import math
from dataclasses import asdict

import pytest

from app.ml.bundle import BundleError, ModelBundle
from app.ml.calibration import sigmoid


def make(**overrides) -> ModelBundle:
    base = dict(
        schema_version=1,
        backbone="dinov2_vits14",
        embedding_dim=2,
        mean=[1.0, 1.0],
        std=[2.0, 2.0],
        weights=[1.0, 2.0],
        bias=0.5,
        platt_a=1.0,
        platt_b=0.0,
        metadata={"trained_on": "demo"},
    )
    base.update(overrides)
    return ModelBundle(**base)


def test_logit_standardizes_then_applies_weights():
    # z = ((3-1)/2, (3-1)/2) = (1, 1); logit = 1*1 + 2*1 + 0.5
    assert make().logit([3.0, 3.0]) == pytest.approx(3.5)


def test_probability_applies_calibration():
    b = make(platt_a=0.5, platt_b=-1.0)
    assert b.probability([3.0, 3.0]) == pytest.approx(sigmoid(0.5 * 3.5 - 1.0))


def test_probability_is_always_between_zero_and_one():
    b = make()
    for v in (-1e6, -3.0, 0.0, 3.0, 1e6):
        assert 0.0 <= b.probability([v, v]) <= 1.0


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "bundle.json"
    original = make()
    original.save(path)
    assert ModelBundle.load(path) == original


def test_load_with_correct_hash_passes(tmp_path):
    path = tmp_path / "bundle.json"
    make().save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert ModelBundle.load(path, expected_sha256=digest) == make()


def test_load_with_wrong_hash_is_rejected(tmp_path):
    path = tmp_path / "bundle.json"
    make().save(path)
    with pytest.raises(BundleError):
        ModelBundle.load(path, expected_sha256="0" * 64)


def test_tampered_file_fails_the_hash_check(tmp_path):
    path = tmp_path / "bundle.json"
    make().save(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_text(path.read_text().replace('"bias": 0.5', '"bias": -9.5'))
    with pytest.raises(BundleError):
        ModelBundle.load(path, expected_sha256=digest)


def test_wrong_feature_length_rejected():
    with pytest.raises(ValueError):
        make().logit([1.0])


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_features_rejected(bad):
    with pytest.raises(ValueError):
        make().logit([bad, 1.0])


@pytest.mark.parametrize(
    "overrides",
    [
        {"schema_version": 2},
        {"backbone": ""},
        {"embedding_dim": 0},
        {"embedding_dim": 3},
        {"weights": [1.0]},
        {"std": [2.0, 0.0]},
        {"std": [2.0, -1.0]},
        {"weights": [1.0, float("nan")]},
        {"bias": float("inf")},
        {"mean": [1.0, "x"]},
        {"platt_a": True},
        {"metadata": {"k": 5}},
        {"metadata": {f"k{i}": "v" for i in range(21)}},
    ],
)
def test_invalid_bundles_rejected(overrides):
    with pytest.raises(BundleError):
        make(**overrides)


def test_not_json_rejected():
    with pytest.raises(BundleError):
        ModelBundle.from_json("this is not json")


def test_unexpected_or_missing_fields_rejected():
    data = asdict(make())
    with pytest.raises(BundleError):
        ModelBundle.from_json(json.dumps({**data, "extra": 1}))
    del data["bias"]
    with pytest.raises(BundleError):
        ModelBundle.from_json(json.dumps(data))


def test_json_with_nan_is_rejected():
    text = json.dumps(asdict(make())).replace('"bias": 0.5', '"bias": NaN')
    with pytest.raises(BundleError):
        ModelBundle.from_json(text)


def test_bundle_file_contains_only_plain_data(tmp_path):
    path = tmp_path / "bundle.json"
    make().save(path)
    parsed = json.loads(path.read_text())
    assert parsed["schema_version"] == 1
    assert all(isinstance(v, (int, float, str, list, dict)) for v in parsed.values())
    assert not math.isnan(parsed["bias"])