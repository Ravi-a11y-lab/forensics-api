"""Turn manifests into an embeddings file for train_head.py.

Every image goes through the same steps as in the API: safe decoding, the
randomized defense, then the backbone. Training therefore sees what serving sees.
Needs numpy; the default backbone also needs torch and transformers (preinstalled
on Kaggle). Never imported by the app.

Example:
    python -m scripts.extract_embeddings --dataset manifest.csv=/data/faces \\
        --holdout-source other_set --out embeddings.npz
"""
import argparse
import random
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from app.ml.dinov2 import DEFAULT_MODEL_ID, load_dinov2
from app.ml.manifest import read_manifest
from app.ml.splits import Sample, assign_splits, summarize
from app.services.adversarial_defense import defend_image
from app.services.image_defense import (
    ImageTooLargeError,
    InvalidImageError,
    load_image_safely,
)

MAX_FILE_BYTES = 20 * 1024 * 1024  # same cap as uploads

EmbedFn = Callable[[Sequence], "np.ndarray"]


def extract_embeddings(
    samples: Sequence[Sample],
    root: Path,
    embed_fn: EmbedFn,
    batch_size: int = 64,
    defense: bool = True,
    seed: int = 0,
) -> tuple["np.ndarray", list[Sample], dict[str, int]]:
    """Embed every sample that can be safely decoded.

    Returns (X, kept_samples, failure_counts); row i of X belongs to kept_samples[i]."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    rng = random.Random(seed)
    root = Path(root).resolve()
    chunks: list = []
    kept: list[Sample] = []
    failures: Counter = Counter()
    batch_images: list = []
    batch_samples: list[Sample] = []

    def flush() -> None:
        if not batch_images:
            return
        emb = np.asarray(embed_fn(list(batch_images)), dtype=np.float32)
        if emb.ndim != 2 or len(emb) != len(batch_images):
            raise ValueError("embed_fn must return one row per image")
        chunks.append(emb)
        kept.extend(batch_samples)
        batch_images.clear()
        batch_samples.clear()

    for sample in samples:
        path = (root / sample.path).resolve()
        if root not in path.parents:  # defence in depth; read_manifest checks too
            failures["outside_dataset_folder"] += 1
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                failures["file_too_large"] += 1
                continue
            data = path.read_bytes()
        except OSError:
            failures["unreadable"] += 1
            continue
        try:
            img = load_image_safely(data)
        except (InvalidImageError, ImageTooLargeError):
            failures["rejected_by_safe_decoder"] += 1
            continue
        if defense:
            img, _ = defend_image(img, rng)
        batch_images.append(img)
        batch_samples.append(sample)
        if len(batch_images) == batch_size:
            flush()
    flush()

    if not chunks:
        raise ValueError("no images could be processed")
    return np.vstack(chunks), kept, dict(failures)


def parse_dataset_arg(value: str) -> tuple[Path, Path]:
    manifest, sep, root = value.partition("=")
    if not sep or not manifest or not root:
        raise argparse.ArgumentTypeError("use MANIFEST.csv=DATASET_FOLDER")
    return Path(manifest), Path(root)


def main(argv: list[str] | None = None, backbone_loader=load_dinov2) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", required=True, type=parse_dataset_arg)
    parser.add_argument("--out", type=Path, default=Path("embeddings.npz"))
    parser.add_argument("--holdout-source", action="append", default=[])
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-defense", dest="defense", action="store_false")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", default="v1")
    args = parser.parse_args(argv)

    started = time.time()
    embed_fn, description = backbone_loader(args.model_id)
    print("backbone:", description)

    all_x, all_samples, all_failures = [], [], Counter()
    for manifest_path, root in args.dataset:
        samples = read_manifest(manifest_path)
        X, kept, failures = extract_embeddings(
            samples, root, embed_fn, args.batch_size, args.defense, args.seed
        )
        print(f"{manifest_path}: embedded {len(kept)} of {len(samples)} images")
        all_x.append(X)
        all_samples.extend(kept)
        all_failures.update(failures)

    splits = assign_splits(all_samples, args.holdout_source, seed=args.split_seed)
    split_of = {(s.source, s.path): name for name, group in splits.items() for s in group}

    X = np.vstack(all_x)
    np.savez(
        args.out,
        X=X,
        y=np.array([s.label for s in all_samples], dtype=np.int64),
        split=np.array([split_of[(s.source, s.path)] for s in all_samples]),
        source=np.array([s.source for s in all_samples]),
    )

    print(f"wrote {args.out}: {X.shape[0]} rows, {X.shape[1]} dimensions")
    print("failures:", dict(all_failures) or "none")
    print("per split:", summarize(splits))
    print(f"defense: {'on' if args.defense else 'off'}; took {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()