from bisect import bisect_left
from collections.abc import Sequence

# Convention used everywhere: label 1 = attack (fake), label 0 = bona fide (real).
# A score is the model's probability that the sample is an attack. A sample is
# flagged as an attack when its score >= threshold.


def _split(scores: Sequence[float], labels: Sequence[int]):
    if not scores or len(scores) != len(labels):
        raise ValueError("scores and labels must be non-empty and the same length")
    if any(y not in (0, 1) for y in labels):
        raise ValueError("labels must be 0 (bona fide) or 1 (attack)")
    # written so that NaN also fails: every comparison with NaN is False
    if any(not (0.0 <= s <= 1.0) for s in scores):
        raise ValueError("scores must be within [0, 1]")
    attacks = sorted(s for s, y in zip(scores, labels) if y == 1)
    bona_fide = sorted(s for s, y in zip(scores, labels) if y == 0)
    if not attacks or not bona_fide:
        raise ValueError("need at least one attack and one bona fide sample")
    return attacks, bona_fide


def _rates(attacks: list[float], bona_fide: list[float], threshold: float):
    apcer = bisect_left(attacks, threshold) / len(attacks)
    bpcer = (len(bona_fide) - bisect_left(bona_fide, threshold)) / len(bona_fide)
    return apcer, bpcer


def apcer_bpcer(
    scores: Sequence[float], labels: Sequence[int], threshold: float
) -> tuple[float, float]:
    """APCER: share of attacks wrongly accepted as real (a fake gets through).
    BPCER: share of bona fide samples wrongly flagged as attacks (a real user blocked)."""
    attacks, bona_fide = _split(scores, labels)
    return _rates(attacks, bona_fide, threshold)


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Probability that a random attack scores higher than a random bona fide
    sample (ties count half). Computed from ranks, with average ranks for ties."""
    _split(scores, labels)
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        average_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    rank_sum = sum(r for r, y in zip(ranks, labels) if y == 1)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def eer(scores: Sequence[float], labels: Sequence[int]) -> tuple[float, float]:
    """Equal error rate and the threshold where APCER and BPCER are closest."""
    attacks, bona_fide = _split(scores, labels)
    best = None
    for t in sorted(set(scores)):
        apcer, bpcer = _rates(attacks, bona_fide, t)
        gap = abs(apcer - bpcer)
        if best is None or gap < best[0]:
            best = (gap, (apcer + bpcer) / 2, t)
    return best[1], best[2]


def threshold_for_apcer(
    scores: Sequence[float], labels: Sequence[int], max_apcer: float
) -> float:
    """Highest threshold whose APCER is at most max_apcer. Raising the threshold
    blocks fewer real users, so the highest valid one minimizes BPCER."""
    if not (0.0 <= max_apcer <= 1.0):
        raise ValueError("max_apcer must be within [0, 1]")
    attacks, bona_fide = _split(scores, labels)
    for t in sorted(set(scores), reverse=True):
        if _rates(attacks, bona_fide, t)[0] <= max_apcer:
            return t
    raise AssertionError("unreachable: the lowest threshold always gives APCER 0")