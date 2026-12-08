import pytest

from app.ml.metrics import apcer_bpcer, eer, roc_auc, threshold_for_apcer

# bona fide (0): 0.1 0.2 0.3 0.6    attacks (1): 0.4 0.7 0.8 0.9
SCORES = [0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9]
LABELS = [0, 0, 0, 0, 1, 1, 1, 1]


def test_perfect_separation():
    scores, labels = [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]
    assert roc_auc(scores, labels) == 1.0
    assert eer(scores, labels)[0] == 0.0
    assert apcer_bpcer(scores, labels, 0.5) == (0.0, 0.0)


def test_inverted_scores_give_auc_zero():
    assert roc_auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0


def test_auc_known_value():
    assert roc_auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)


def test_all_tied_scores_give_auc_half():
    assert roc_auc([0.5] * 6, [0, 0, 0, 1, 1, 1]) == pytest.approx(0.5)


def test_auc_ignores_monotonic_rescaling():
    squared = [s**2 for s in SCORES]
    assert roc_auc(squared, LABELS) == pytest.approx(roc_auc(SCORES, LABELS))


def test_apcer_bpcer_at_threshold():
    # at 0.6: one attack (0.4) is below it, one bona fide (0.6) is at or above it
    assert apcer_bpcer(SCORES, LABELS, 0.6) == (0.25, 0.25)


def test_threshold_boundary_is_inclusive_for_flagging():
    # a score exactly at the threshold counts as flagged
    assert apcer_bpcer([0.5, 0.5], [0, 1], 0.5) == (0.0, 1.0)


def test_eer_value_and_threshold():
    value, threshold = eer(SCORES, LABELS)
    assert value == pytest.approx(0.25)
    assert threshold == pytest.approx(0.6)


def test_threshold_for_zero_apcer():
    t = threshold_for_apcer(SCORES, LABELS, 0.0)
    assert t == pytest.approx(0.4)
    assert apcer_bpcer(SCORES, LABELS, t) == (0.0, 0.25)


def test_threshold_for_looser_apcer_blocks_fewer_real_users():
    t = threshold_for_apcer(SCORES, LABELS, 0.25)
    assert t == pytest.approx(0.7)
    assert apcer_bpcer(SCORES, LABELS, t) == (0.25, 0.0)


@pytest.mark.parametrize(
    "scores,labels",
    [
        ([], []),
        ([0.1, 0.2], [0]),
        ([0.1, 0.2], [0, 0]),
        ([0.1, 0.9], [0, 2]),
        ([0.1, 1.5], [0, 1]),
        ([0.1, float("nan")], [0, 1]),
    ],
)
def test_invalid_inputs_rejected(scores, labels):
    with pytest.raises(ValueError):
        roc_auc(scores, labels)


def test_invalid_max_apcer_rejected():
    with pytest.raises(ValueError):
        threshold_for_apcer(SCORES, LABELS, 1.5)