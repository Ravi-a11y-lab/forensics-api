import hashlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Sample:
    path: str
    label: int  # 1 = fake, 0 = real
    source: str  # dataset or generator the sample came from
    group: str  # identity or original video id; a group never gets split apart


def _check_ratios(ratios: Sequence[float]) -> None:
    if len(ratios) != 3 or any(r <= 0 for r in ratios):
        raise ValueError("ratios must be three positive numbers (train, val, test)")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("ratios must sum to 1")


def split_for_group(
    group_key: str,
    seed: str = "v1",
    ratios: Sequence[float] = (0.70, 0.15, 0.15),
) -> str:
    """Deterministically map a group to train, val or test.

    Uses a hash instead of a random generator, so the assignment never changes
    between runs, machines or Python versions, and the same group always lands
    in the same split even when new data is added later.
    """
    _check_ratios(ratios)
    digest = hashlib.sha256(f"{seed}:{group_key}".encode()).digest()
    x = int.from_bytes(digest[:8], "big") / 2**64  # uniform in [0, 1)
    if x < ratios[0]:
        return "train"
    if x < ratios[0] + ratios[1]:
        return "val"
    return "test"


def assign_splits(
    samples: Iterable[Sample],
    holdout_sources: Iterable[str] = (),
    seed: str = "v1",
    ratios: Sequence[float] = (0.70, 0.15, 0.15),
) -> dict[str, list[Sample]]:
    """Split samples by group. Sources listed in holdout_sources go entirely
    into 'ood_test' (out-of-distribution test) and are never seen in training."""
    holdout = set(holdout_sources)
    out: dict[str, list[Sample]] = {name: [] for name in (*SPLITS, "ood_test")}
    for s in samples:
        if s.source in holdout:
            out["ood_test"].append(s)
        else:
            out[split_for_group(f"{s.source}/{s.group}", seed, ratios)].append(s)
    return out


def find_leaks(splits: dict[str, list[Sample]]) -> set[tuple[str, str]]:
    """Return (source, group) pairs that appear in more than one split."""
    seen: dict[tuple[str, str], set[str]] = {}
    for name, samples in splits.items():
        for s in samples:
            seen.setdefault((s.source, s.group), set()).add(name)
    return {key for key, names in seen.items() if len(names) > 1}


def summarize(splits: dict[str, list[Sample]]) -> dict[str, dict[str, int]]:
    """Real and fake counts per split, to spot class imbalance early."""
    return {
        name: {
            "real": Counter(s.label for s in samples)[0],
            "fake": Counter(s.label for s in samples)[1],
        }
        for name, samples in splits.items()
    }