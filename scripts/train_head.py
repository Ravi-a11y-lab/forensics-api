"""Train a linear head on frozen embeddings and write a model bundle.

Runs on Kaggle, Colab or locally. Needs numpy and scikit-learn
(requirements-train.txt). Never imported by the app.

Input: an .npz file with arrays X (n x dim floats), y (0 = real, 1 = fake) and
split (strings: train, val, test, ood_test).
"""
import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from app.ml.bundle import ModelBundle
from app.ml.calibration import expected_calibration_error, fit_platt, log_loss, sigmoid
from app.ml.metrics import apcer_bpcer, eer, roc_auc, threshold_for_apcer

SPLIT_NAMES = ("train", "val", "test", "ood_test")


def train_bundle(
    X,
    y,
    split,
    backbone: str,
    max_apcer: float = 0.05,
    c: float = 1.0,
    metadata: dict | None = None,
    seed: int = 0,
) -> tuple[ModelBundle, dict]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    split = np.asarray(split)
    if X.ndim != 2 or not (len(X) == len(y) == len(split)):
        raise ValueError("X must be 2-D and X, y, split must have the same length")
    masks = {name: split == name for name in SPLIT_NAMES}
    for needed in ("train", "val"):
        if not masks[needed].any():
            raise ValueError(f"no samples in the {needed} split")

    # Standardization statistics come from the training split only.
    mean = X[masks["train"]].mean(axis=0)
    std = X[masks["train"]].std(axis=0)
    std[std < 1e-8] = 1.0
    Z = (X - mean) / std

    clf = LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed)
    clf.fit(Z[masks["train"]], y[masks["train"]])
    logits = clf.decision_function(Z)

    # Calibration is fitted on the validation split only.
    val_logits = logits[masks["val"]].tolist()
    val_y = y[masks["val"]].tolist()
    platt = fit_platt(val_logits, val_y)
    val_probs = [platt.predict(v) for v in val_logits]
    raw_probs = [sigmoid(v) for v in val_logits]
    threshold = threshold_for_apcer(val_probs, val_y, max_apcer)

    report: dict = {
        "backbone": backbone,
        "max_apcer_target": max_apcer,
        "threshold": round(threshold, 4),
        "calibration": {
            "platt_a": round(platt.a, 4),
            "platt_b": round(platt.b, 4),
            "ece_before": round(expected_calibration_error(raw_probs, val_y), 4),
            "ece_after": round(expected_calibration_error(val_probs, val_y), 4),
            "log_loss_before": round(log_loss(raw_probs, val_y), 4),
            "log_loss_after": round(log_loss(val_probs, val_y), 4),
        },
        "splits": {},
    }
    for name in ("val", "test", "ood_test"):
        if not masks[name].any():
            continue
        labels = y[masks[name]].tolist()
        probs = [platt.predict(v) for v in logits[masks[name]].tolist()]
        try:
            apcer, bpcer = apcer_bpcer(probs, labels, threshold)
            report["splits"][name] = {
                "n": len(labels),
                "auc": round(roc_auc(probs, labels), 4),
                "eer": round(eer(probs, labels)[0], 4),
                "apcer": round(apcer, 4),
                "bpcer": round(bpcer, 4),
            }
        except ValueError:
            report["splits"][name] = {"n": len(labels), "skipped": "needs both classes"}

    meta = {
        "trained": date.today().isoformat(),
        "n_train": str(int(masks["train"].sum())),
        "c": str(c),
        **(metadata or {}),
    }
    bundle = ModelBundle(
        schema_version=1,
        backbone=backbone,
        embedding_dim=int(X.shape[1]),
        mean=mean.tolist(),
        std=std.tolist(),
        weights=clf.coef_[0].tolist(),
        bias=float(clf.intercept_[0]),
        platt_a=platt.a,
        platt_b=platt.b,
        metadata={k: str(v) for k, v in meta.items()},
    )
    return bundle, report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", type=Path)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--max-apcer", type=float, default=0.05)
    parser.add_argument("--c", type=float, default=1.0)
    args = parser.parse_args(argv)

    # allow_pickle=False: loading a pickled array can run code, so refuse it.
    data = np.load(args.embeddings, allow_pickle=False)
    bundle, report = train_bundle(
        data["X"], data["y"], data["split"], args.backbone, args.max_apcer, args.c
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = args.out_dir / "bundle.json"
    bundle.save(bundle_path)
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    digest = hashlib.sha256(bundle_path.read_bytes()).hexdigest()

    print(f"bundle:  {bundle_path}")
    print(f"sha256:  {digest}")
    print(json.dumps(report["splits"], indent=2))


if __name__ == "__main__":
    main()