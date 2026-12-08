import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.ml.calibration import sigmoid

SCHEMA_VERSION = 1
MAX_DIM = 8192
MAX_FILE_BYTES = 10 * 1024 * 1024
FIELDS = {
    "schema_version",
    "backbone",
    "embedding_dim",
    "mean",
    "std",
    "weights",
    "bias",
    "platt_a",
    "platt_b",
    "metadata",
}


class BundleError(ValueError):
    pass


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


@dataclass(frozen=True)
class ModelBundle:
    """Everything needed to score an embedding: standardization, a linear head
    and the calibration mapping. Plain numbers in JSON: nothing executable."""

    schema_version: int
    backbone: str
    embedding_dim: int
    mean: list[float]
    std: list[float]
    weights: list[float]
    bias: float
    platt_a: float
    platt_b: float
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise BundleError(f"unsupported schema_version {self.schema_version!r}")
        if not isinstance(self.backbone, str) or not 0 < len(self.backbone) <= 100:
            raise BundleError("backbone must be a short non-empty string")
        dim = self.embedding_dim
        if not isinstance(dim, int) or isinstance(dim, bool) or not 1 <= dim <= MAX_DIM:
            raise BundleError("embedding_dim out of range")
        for name in ("mean", "std", "weights"):
            values = getattr(self, name)
            if not isinstance(values, list) or len(values) != dim:
                raise BundleError(f"{name} must be a list of length embedding_dim")
            if not all(_number(v) for v in values):
                raise BundleError(f"{name} must contain only finite numbers")
        if any(s <= 0 for s in self.std):
            raise BundleError("std values must be positive")
        for name in ("bias", "platt_a", "platt_b"):
            if not _number(getattr(self, name)):
                raise BundleError(f"{name} must be a finite number")
        meta = self.metadata
        if not isinstance(meta, dict) or len(meta) > 20:
            raise BundleError("metadata must be a small dict")
        for k, v in meta.items():
            if not (isinstance(k, str) and isinstance(v, str) and len(k) <= 100 and len(v) <= 200):
                raise BundleError("metadata keys and values must be short strings")

    def logit(self, features: Sequence[float]) -> float:
        if len(features) != self.embedding_dim:
            raise ValueError("feature vector has the wrong length")
        if not all(math.isfinite(f) for f in features):
            raise ValueError("features must be finite numbers")
        return (
            sum(w * (f - m) / s for w, f, m, s in zip(self.weights, features, self.mean, self.std))
            + self.bias
        )

    def probability(self, features: Sequence[float]) -> float:
        return sigmoid(self.platt_a * self.logit(features) + self.platt_b)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, indent=2)

    @classmethod
    def from_json(cls, text: str) -> "ModelBundle":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise BundleError("bundle is not valid JSON") from exc
        if not isinstance(data, dict) or set(data) != FIELDS:
            raise BundleError("bundle has missing or unexpected fields")
        return cls(**data)

    def save(self, path: Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path, expected_sha256: str | None = None) -> "ModelBundle":
        raw = Path(path).read_bytes()
        if len(raw) > MAX_FILE_BYTES:
            raise BundleError("bundle file is too large")
        if expected_sha256 is not None:
            if hashlib.sha256(raw).hexdigest() != expected_sha256.lower():
                raise BundleError("bundle file does not match its expected hash")
        try:
            return cls.from_json(raw.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise BundleError("bundle is not valid UTF-8") from exc