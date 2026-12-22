from pathlib import Path

import pytest

from app.ml.manifest import (
    label_from_path,
    read_manifest,
    scan_directory,
    subsample,
    write_manifest,
)
from app.ml.splits import Sample
from scripts.make_manifest import main


def touch(root: Path, *relative: str) -> None:
    for r in relative:
        p = root / r
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")


@pytest.fixture
def tree(tmp_path):
    touch(
        tmp_path,
        "real/a.jpg",
        "real/b.PNG",
        "fake/c.jpg",
        "fake/sub/d.jpeg",
        "other/e.jpg",
        "real/notes.txt",
        "real/fake/both.jpg",
    )
    return tmp_path


def test_labels_come_from_folder_names(tree):
    samples = {s.path: s.label for s in scan_directory(tree, "ds").samples}
    assert samples == {"real/a.jpg": 0, "real/b.PNG": 0, "fake/c.jpg": 1, "fake/sub/d.jpeg": 1}


def test_ambiguous_and_non_image_files_are_skipped_and_counted(tree):
    result = scan_directory(tree, "ds")
    assert result.skipped == {"ambiguous_label": 2, "not_an_image": 1}


def test_only_whole_folder_names_count():
    assert label_from_path(Path("real_vs_fake/real-vs-fake/train/fake/x.jpg")) == 1
    assert label_from_path(Path("real_vs_fake/train/x.jpg")) is None
    assert label_from_path(Path("Real/x.jpg")) == 0


def test_custom_folder_names():
    assert label_from_path(Path("genuine/x.jpg"), ("genuine",), ("synthetic",)) == 0
    assert label_from_path(Path("synthetic/x.jpg"), ("genuine",), ("synthetic",)) == 1


def test_group_by_file_and_parent(tree):
    by_file = {s.path: s.group for s in scan_directory(tree, "ds").samples}
    by_parent = {s.path: s.group for s in scan_directory(tree, "ds", group_by="parent").samples}
    assert by_file["fake/sub/d.jpeg"] == "fake/sub/d.jpeg"
    assert by_parent["fake/sub/d.jpeg"] == "fake/sub"
    assert by_parent["real/a.jpg"] == by_parent["real/b.PNG"] == "real"


def test_invalid_arguments_rejected(tmp_path):
    with pytest.raises(ValueError):
        scan_directory(tmp_path, "ds", group_by="video")
    with pytest.raises(ValueError):
        scan_directory(tmp_path / "missing", "ds")


def test_scan_is_deterministic(tree):
    assert scan_directory(tree, "ds").samples == scan_directory(tree, "ds").samples


def make_samples(n_real: int, n_fake: int):
    return [Sample(f"real/{i}.jpg", 0, "ds", f"real/{i}.jpg") for i in range(n_real)] + [
        Sample(f"fake/{i}.jpg", 1, "ds", f"fake/{i}.jpg") for i in range(n_fake)
    ]


def test_subsample_caps_each_class_and_is_deterministic():
    samples = make_samples(50, 30)
    a = subsample(samples, 10)
    assert a == subsample(samples, 10)
    assert sum(1 for s in a if s.label == 0) == 10
    assert sum(1 for s in a if s.label == 1) == 10


def test_subsample_keeps_everything_when_cap_is_large():
    samples = make_samples(5, 3)
    assert len(subsample(samples, 100)) == 8


def test_subsample_seed_changes_selection():
    samples = make_samples(100, 100)
    assert subsample(samples, 10, seed="v1") != subsample(samples, 10, seed="v2")


def test_subsample_rejects_bad_cap():
    with pytest.raises(ValueError):
        subsample(make_samples(2, 2), 0)


def test_manifest_round_trip(tmp_path):
    samples = [Sample("real/a.jpg", 0, "ds", "g1"), Sample("fake/b.jpg", 1, "ds", "g2")]
    path = tmp_path / "m.csv"
    write_manifest(samples, path)
    assert read_manifest(path) == samples


@pytest.mark.parametrize(
    "row",
    [
        "/etc/passwd,0,ds,g",
        "../secret.jpg,0,ds,g",
        "a/../../secret.jpg,0,ds,g",
        "..\\secret.jpg,0,ds,g",
        "C:/secret.jpg,0,ds,g",
        "a.jpg,2,ds,g",
        "a.jpg,0,,g",
        "a.jpg,0,ds,",
        "a.jpg,0,ds",
        ",0,ds,g",
    ],
)
def test_unsafe_or_malformed_rows_rejected(tmp_path, row):
    path = tmp_path / "m.csv"
    path.write_text("path,label,source,group\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(path)


def test_wrong_header_rejected(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("file,label\nreal/a.jpg,0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(path)


def test_command_line_writes_a_readable_manifest(tree, tmp_path, capsys):
    out = tmp_path / "manifest.csv"
    main([str(tree), "--source", "ds", "--out", str(out)])
    assert len(read_manifest(out)) == 4
    assert "2 real, 2 fake" in capsys.readouterr().out


def test_command_line_respects_max_per_class(tree, tmp_path):
    out = tmp_path / "manifest.csv"
    main([str(tree), "--source", "ds", "--out", str(out), "--max-per-class", "1"])
    assert len(read_manifest(out)) == 2


def test_command_line_fails_when_nothing_is_labelled(tmp_path):
    touch(tmp_path, "x/a.jpg")
    with pytest.raises(SystemExit):
        main([str(tmp_path), "--source", "ds", "--out", str(tmp_path / "m.csv")])

def test_subsample_does_not_bias_the_later_train_val_test_split():
    from app.ml.splits import assign_splits

    kept = subsample(make_samples(5000, 5000), 1000)
    splits = assign_splits(kept)
    total = len(kept)
    assert 0.62 <= len(splits["train"]) / total <= 0.78
    assert 0.10 <= len(splits["val"]) / total <= 0.20
    assert 0.10 <= len(splits["test"]) / total <= 0.20