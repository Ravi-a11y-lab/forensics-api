"""Scan a dataset folder and write a manifest CSV (path, label, source, group).

Labels come from folder names: a folder called "real" means real, "fake" means
fake. Stored paths are relative to the dataset folder.

Example:
    python -m scripts.make_manifest /data/faces --source faces_a --max-per-class 10000
"""
import argparse
from pathlib import Path

from app.ml.manifest import scan_directory, subsample, write_manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", required=True, help="name of this dataset")
    parser.add_argument("--out", type=Path, default=Path("manifest.csv"))
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--seed", default="v1")
    parser.add_argument("--group-by", choices=["file", "parent"], default="file")
    parser.add_argument("--real-names", nargs="+", default=["real"])
    parser.add_argument("--fake-names", nargs="+", default=["fake"])
    args = parser.parse_args(argv)

    result = scan_directory(
        args.root,
        args.source,
        tuple(args.real_names),
        tuple(args.fake_names),
        args.group_by,
    )
    samples = result.samples
    if not samples:
        raise SystemExit("no labelled images found; check the folder names")
    if args.max_per_class:
        samples = subsample(samples, args.max_per_class, args.seed)

    write_manifest(samples, args.out)
    real = sum(1 for s in samples if s.label == 0)
    print(f"wrote {args.out}: {real} real, {len(samples) - real} fake")
    print(f"skipped: {result.skipped or 'nothing'}")


if __name__ == "__main__":
    main()