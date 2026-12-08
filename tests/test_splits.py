import pytest

from app.ml.splits import (
    Sample,
    assign_splits,
    find_leaks,
    split_for_group,
    summarize,
)


def make(n_groups: int, per_group: int = 3, source: str = "ds_a"):
    return [
        Sample(f"{source}/g{g}/{i}.jpg", (g + i) % 2, source, f"g{g}")
        for g in range(n_groups)
        for i in range(per_group)
    ]


def test_assignment_is_deterministic():
    assert [split_for_group(f"g{i}") for i in range(50)] == [
        split_for_group(f"g{i}") for i in range(50)
    ]


def test_different_seed_changes_some_assignments():
    a = [split_for_group(f"g{i}", seed="v1") for i in range(200)]
    b = [split_for_group(f"g{i}", seed="v2") for i in range(200)]
    assert a != b


def test_ratios_are_respected_on_many_groups():
    names = [split_for_group(f"g{i}") for i in range(10_000)]
    assert 0.67 <= names.count("train") / len(names) <= 0.73
    assert 0.12 <= names.count("val") / len(names) <= 0.18
    assert 0.12 <= names.count("test") / len(names) <= 0.18


def test_a_group_is_never_split_apart():
    splits = assign_splits(make(300, per_group=5))
    assert find_leaks(splits) == set()


def test_all_samples_are_kept():
    samples = make(100)
    splits = assign_splits(samples)
    assert sum(len(v) for v in splits.values()) == len(samples)


def test_holdout_source_goes_only_to_ood_test():
    samples = make(50, source="ds_a") + make(50, source="ds_b")
    splits = assign_splits(samples, holdout_sources=["ds_b"])
    assert {s.source for s in splits["ood_test"]} == {"ds_b"}
    for name in ("train", "val", "test"):
        assert all(s.source == "ds_a" for s in splits[name])


def test_find_leaks_detects_a_leak():
    a = Sample("x/1.jpg", 0, "ds_a", "g1")
    b = Sample("x/2.jpg", 1, "ds_a", "g1")
    assert find_leaks({"train": [a], "test": [b], "val": []}) == {("ds_a", "g1")}


def test_same_group_id_in_different_sources_is_not_a_leak():
    a = Sample("x/1.jpg", 0, "ds_a", "g1")
    b = Sample("y/1.jpg", 0, "ds_b", "g1")
    assert find_leaks({"train": [a], "test": [b]}) == set()


@pytest.mark.parametrize(
    "ratios", [(0.5, 0.5), (0.7, 0.2, 0.2), (0.8, 0.2, 0.0), (1.2, -0.1, -0.1)]
)
def test_invalid_ratios_rejected(ratios):
    with pytest.raises(ValueError):
        split_for_group("g1", ratios=ratios)


def test_summarize_counts_real_and_fake():
    samples = [
        Sample("a", 0, "s", "g1"),
        Sample("b", 1, "s", "g2"),
        Sample("c", 1, "s", "g3"),
    ]
    out = summarize({"train": samples, "val": []})
    assert out["train"] == {"real": 1, "fake": 2}
    assert out["val"] == {"real": 0, "fake": 0}