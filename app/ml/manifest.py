import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.ml.splits import Sample

# Same formats the upload service accepts (image_defense.ALLOWED_FORMATS).
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
FIELDS = ["path", "label", "source", "group"]


@dataclass(frozen=True)
class ScanResult:
    samples: list[Sample]
    skipped: dict[str, int]


def label_from_path(
    relative: Path,
    real_names: tuple[str, ...] = ("real",),
    fake_names: tuple[str, ...] = ("fake",),
) -> int | None:
    """0 = real, 1 = fake, or None when the folders say neither or both.

    Only whole folder names count, so "real_vs_fake" is not a "real" folder."""
    folders = {part.lower() for part in relative.parts[:-1]}
    is_real = bool(folders & {n.lower() for n in real_names})
    is_fake = bool(folders & {n.lower() for n in fake_names})
    if is_real == is_fake:
        return None
    return 0 if is_real else 1


def scan_directory(
    root: Path,
    source: str,
    real_names: tuple[str, ...] = ("real",),
    fake_names: tuple[str, ...] = ("fake",),
    group_by: str = "file",
) -> ScanResult:
    """Walk a dataset folder and label images by the folder they sit in.

    group_by="file": every image is its own group.
    group_by="parent": images in the same folder (a person or a video) stay together.
    Stored paths are relative to root, so a manifest works on any machine."""
    if group_by not in ("file", "parent"):
        raise ValueError("group_by must be 'file' or 'parent'")
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"{root} is not a directory")

    samples: list[Sample] = []
    skipped: Counter = Counter()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            skipped["not_an_image"] += 1
            continue
        relative = path.relative_to(root)
        label = label_from_path(relative, real_names, fake_names)
        if label is None:
            skipped["ambiguous_label"] += 1
            continue
        posix = relative.as_posix()
        group = posix if group_by == "file" else relative.parent.as_posix()
        samples.append(Sample(path=posix, label=label, source=source, group=group))
    return ScanResult(samples, dict(skipped))


def subsample(samples: list[Sample], max_per_class: int, seed: str = "v1") -> list[Sample]:
    """Keep at most max_per_class samples of each label, chosen by hash order so
    the same input always gives the same selection."""
    if max_per_class < 1:
        raise ValueError("max_per_class must be at least 1")
    kept: list[Sample] = []
    for label in (0, 1):
        pool = [s for s in samples if s.label == label]
        pool.sort(key=lambda s: hashlib.sha256(f"{seed}:{s.source}/{s.path}".encode()).hexdigest())
        kept.extend(pool[:max_per_class])
    return sorted(kept, key=lambda s: (s.source, s.path))


def write_manifest(samples: list[Sample], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for s in samples:
            writer.writerow([s.path, s.label, s.source, s.group])


def _safe_relative(path: str) -> bool:
    return (
        bool(path)
        and "\\" not in path
        and ":" not in path
        and not path.startswith("/")
        and ".." not in path.split("/")
    )


def read_manifest(path: Path) -> list[Sample]:
    """Read a manifest, refusing paths that could escape the dataset folder."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        if next(reader, None) != FIELDS:
            raise ValueError(f"manifest header must be exactly {FIELDS}")
        samples = []
        for line_no, row in enumerate(reader, start=2):
            if len(row) != len(FIELDS):
                raise ValueError(f"line {line_no}: expected {len(FIELDS)} columns")
            file_path, label, source, group = row
            if label not in ("0", "1"):
                raise ValueError(f"line {line_no}: label must be 0 or 1")
            if not source or not group:
                raise ValueError(f"line {line_no}: source and group must not be empty")
            if not _safe_relative(file_path):
                raise ValueError(f"line {line_no}: unsafe path {file_path!r}")
            samples.append(Sample(file_path, int(label), source, group))
    return samples