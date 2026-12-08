import argparse
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
from PIL import Image  # noqa: E402

from app.ml.manifest import write_manifest  # noqa: E402
from app.ml.splits import Sample  # noqa: E402
from scripts import extract_embeddings as ex  # noqa: E402
from scripts.extract_embeddings import extract_embeddings, main, parse_dataset_arg  # noqa: E402


def mean_color(images):
    """Fake backbone: each image becomes its average colour, scaled to 0..1."""
    return np.array([np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) / 255.0 for im in images])


def save_png(path: Path, color) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path)


def sample(path: str, label: int = 0, source: str = "ds") -> Sample:
    return Sample(path, label, source, path)


def test_rows_line_up_with_samples(tmp_path):
    save_png(tmp_path / "real/a.png", (200, 0, 0))
    save_png(tmp_path / "fake/b.png", (0, 0, 200))
    samples = [sample("real/a.png", 0), sample("fake/b.png", 1)]
    X, kept, failures = extract_embeddings(samples, tmp_path, mean_color, defense=False)
    assert kept == samples and failures == {}
    assert X.shape == (2, 3)
    assert X[0] == pytest.approx([200 / 255, 0, 0], abs=0.01)
    assert X[1] == pytest.approx([0, 0, 200 / 255], abs=0.01)


def test_defense_changes_pixels_only_slightly(tmp_path):
    save_png(tmp_path / "a.png", (120, 60, 30))
    plain, _, _ = extract_embeddings([sample("a.png")], tmp_path, mean_color, defense=False)
    defended, _, _ = extract_embeddings([sample("a.png")], tmp_path, mean_color, defense=True)
    assert np.abs(plain - defended).max() < 0.05


def test_defense_draws_are_reproducible_for_a_seed(tmp_path):
    save_png(tmp_path / "a.png", (120, 60, 30))
    a, _, _ = extract_embeddings([sample("a.png")], tmp_path, mean_color, seed=5)
    b, _, _ = extract_embeddings([sample("a.png")], tmp_path, mean_color, seed=5)
    assert np.array_equal(a, b)


def test_bad_files_are_counted_and_skipped(tmp_path):
    save_png(tmp_path / "good.png", (10, 10, 10))
    (tmp_path / "broken.png").write_bytes(b"\x89PNG\r\n\x1a\n not really")
    samples = [sample("good.png"), sample("broken.png"), sample("missing.png")]
    X, kept, failures = extract_embeddings(samples, tmp_path, mean_color)
    assert [s.path for s in kept] == ["good.png"]
    assert failures == {"rejected_by_safe_decoder": 1, "unreadable": 1}


def test_paths_escaping_the_dataset_folder_are_refused(tmp_path):
    root = tmp_path / "data"
    save_png(root / "ok.png", (1, 2, 3))
    save_png(tmp_path / "outside.png", (9, 9, 9))
    samples = [sample("ok.png"), sample("../outside.png")]
    _, kept, failures = extract_embeddings(samples, root, mean_color)
    assert [s.path for s in kept] == ["ok.png"]
    assert failures == {"outside_dataset_folder": 1}


def test_oversized_files_are_refused(tmp_path, monkeypatch):
    save_png(tmp_path / "a.png", (1, 2, 3))
    save_png(tmp_path / "b.png", (4, 5, 6))
    monkeypatch.setattr(ex, "MAX_FILE_BYTES", 10)
    with pytest.raises(ValueError):  # everything was refused
        extract_embeddings([sample("a.png"), sample("b.png")], tmp_path, mean_color)


def test_images_are_embedded_in_batches(tmp_path):
    sizes = []

    def spy(images):
        sizes.append(len(images))
        return mean_color(images)

    for i in range(5):
        save_png(tmp_path / f"{i}.png", (i, i, i))
    extract_embeddings([sample(f"{i}.png") for i in range(5)], tmp_path, spy, batch_size=2)
    assert sizes == [2, 2, 1]


def test_wrong_embedding_shape_rejected(tmp_path):
    save_png(tmp_path / "a.png", (1, 2, 3))
    with pytest.raises(ValueError):
        extract_embeddings([sample("a.png")], tmp_path, lambda imgs: np.zeros((2, 3)))


def test_nothing_processable_rejected(tmp_path):
    with pytest.raises(ValueError):
        extract_embeddings([sample("missing.png")], tmp_path, mean_color)


def test_invalid_batch_size_rejected(tmp_path):
    with pytest.raises(ValueError):
        extract_embeddings([], tmp_path, mean_color, batch_size=0)


def test_dataset_argument_parsing():
    assert parse_dataset_arg("m.csv=/data/x") == (Path("m.csv"), Path("/data/x"))
    for bad in ("m.csv", "=x", "m.csv="):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_dataset_arg(bad)


def build_dataset(root: Path, source: str, per_class: int):
    samples = []
    for i in range(per_class):
        save_png(root / f"real/{i}.png", (40 + i % 5, 40, 40))
        save_png(root / f"fake/{i}.png", (200 - i % 5, 40, 40))
        samples += [
            Sample(f"real/{i}.png", 0, source, f"real/{i}.png"),
            Sample(f"fake/{i}.png", 1, source, f"fake/{i}.png"),
        ]
    manifest = root / "manifest.csv"
    write_manifest(samples, manifest)
    return manifest


def fake_loader(model_id):
    return mean_color, "fake backbone"


def test_command_line_writes_the_expected_arrays_and_holds_out_a_source(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    ma, mb = build_dataset(a, "set_a", 20), build_dataset(b, "set_b", 10)
    out = tmp_path / "emb.npz"
    main(
        ["--dataset", f"{ma}={a}", "--dataset", f"{mb}={b}", "--holdout-source", "set_b",
         "--out", str(out), "--batch-size", "7"],
        backbone_loader=fake_loader,
    )
    data = np.load(out, allow_pickle=False)
    assert data["X"].shape == (60, 3)
    assert set(data["split"][data["source"] == "set_b"]) == {"ood_test"}
    assert "ood_test" not in set(data["split"][data["source"] == "set_a"])
    assert "fake backbone" in capsys.readouterr().out


def test_output_feeds_straight_into_head_training(tmp_path):
    pytest.importorskip("sklearn")
    from scripts.train_head import train_bundle

    root = tmp_path / "d"
    manifest = build_dataset(root, "set_a", 150)
    out = tmp_path / "emb.npz"
    main(["--dataset", f"{manifest}={root}", "--out", str(out)], backbone_loader=fake_loader)
    data = np.load(out, allow_pickle=False)
    bundle, report = train_bundle(data["X"], data["y"], data["split"], "fake")
    assert bundle.embedding_dim == 3
    assert report["splits"]["test"]["auc"] > 0.9