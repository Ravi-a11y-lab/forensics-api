import hashlib

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from app.ml.bundle import ModelBundle  # noqa: E402
from app.ml.metrics import roc_auc  # noqa: E402
from scripts.train_head import main, train_bundle  # noqa: E402

DIM = 16


def synthetic(seed: int = 0):
    """Two Gaussian classes; fakes are shifted on the first 4 dimensions.
    The ood split is shifted less, like a generator the model has not seen."""
    rng = np.random.default_rng(seed)
    X, y, split = [], [], []
    plan = [("train", 100, 1.5), ("val", 40, 1.5), ("test", 40, 1.5), ("ood_test", 30, 1.0)]
    for name, n, shift in plan:
        real = rng.normal(0, 1, (n, DIM))
        fake = rng.normal(0, 1, (n, DIM))
        fake[:, :4] += shift
        X.extend([real, fake])
        y.extend([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
        split.extend([np.array([name] * n)] * 2)
    return np.vstack(X), np.concatenate(y), np.concatenate(split)


def test_produces_a_valid_bundle_with_good_separation():
    X, y, split = synthetic()
    bundle, report = train_bundle(X, y, split, "demo-backbone")
    assert bundle.embedding_dim == DIM
    assert bundle.backbone == "demo-backbone"
    assert report["splits"]["test"]["auc"] > 0.9


def test_report_matches_what_the_bundle_computes():
    X, y, split = synthetic()
    bundle, report = train_bundle(X, y, split, "demo")
    mask = split == "test"
    probs = [bundle.probability(row) for row in X[mask].tolist()]
    assert roc_auc(probs, y[mask].tolist()) == pytest.approx(
        report["splits"]["test"]["auc"], abs=1e-3
    )


def test_unseen_source_scores_lower_but_beats_chance():
    X, y, split = synthetic()
    _, report = train_bundle(X, y, split, "demo")
    assert 0.6 < report["splits"]["ood_test"]["auc"] <= report["splits"]["test"]["auc"] + 0.05


def test_threshold_meets_the_apcer_target_on_validation():
    X, y, split = synthetic()
    _, report = train_bundle(X, y, split, "demo", max_apcer=0.05)
    assert report["splits"]["val"]["apcer"] <= 0.05


def test_calibration_keeps_error_small():
    X, y, split = synthetic()
    _, report = train_bundle(X, y, split, "demo")
    assert report["calibration"]["ece_after"] < 0.1


def test_missing_validation_split_rejected():
    X, y, split = synthetic()
    keep = split != "val"
    with pytest.raises(ValueError):
        train_bundle(X[keep], y[keep], split[keep], "demo")


def test_single_class_training_data_rejected():
    X, y, split = synthetic()
    y = np.where(split == "train", 0, y)
    with pytest.raises(ValueError):
        train_bundle(X, y, split, "demo")


def test_mismatched_lengths_rejected():
    X, y, split = synthetic()
    with pytest.raises(ValueError):
        train_bundle(X, y[:-1], split, "demo")


def test_command_line_writes_bundle_report_and_prints_matching_hash(tmp_path, capsys):
    X, y, split = synthetic()
    src = tmp_path / "emb.npz"
    np.savez(src, X=X, y=y, split=split)
    out = tmp_path / "out"
    main([str(src), "--backbone", "demo", "--out-dir", str(out)])
    digest = hashlib.sha256((out / "bundle.json").read_bytes()).hexdigest()
    assert digest in capsys.readouterr().out
    assert (out / "report.json").exists()
    assert ModelBundle.load(out / "bundle.json", expected_sha256=digest).embedding_dim == DIM


def test_command_line_refuses_pickled_arrays(tmp_path):
    X, y, split = synthetic()
    src = tmp_path / "evil.npz"
    np.savez(src, X=X, y=y, split=np.array(["train", None] * (len(y) // 2), dtype=object))
    with pytest.raises(ValueError):
        main([str(src), "--backbone", "demo", "--out-dir", str(tmp_path / "o")])