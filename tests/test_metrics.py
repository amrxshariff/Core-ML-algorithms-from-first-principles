"""Hand-rolled metrics must agree with sklearn, and handle the degenerate cases."""

import pytest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from spam_filter.metrics import Confusion, confusion

CASES = [
    ([1, 1, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0]),
    ([1, 1, 1, 1], [1, 1, 1, 1]),
    ([0, 0, 0, 1], [0, 0, 0, 0]),
    ([0, 1, 0, 1], [1, 0, 1, 0]),
]


@pytest.mark.parametrize("y_true,y_pred", CASES)
def test_matches_sklearn(y_true, y_pred):
    c = confusion(y_true, y_pred)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], zero_division=0
    )
    assert c.accuracy == pytest.approx(accuracy_score(y_true, y_pred))
    assert c.precision == pytest.approx(p[0])
    assert c.recall == pytest.approx(r[0])
    assert c.f1 == pytest.approx(f[0])


def test_counts_are_tallied_correctly():
    c = confusion([1, 1, 0, 0], [1, 0, 1, 0])
    assert (c.tp, c.fp, c.fn, c.tn) == (1, 1, 1, 1)


def test_f1_is_the_harmonic_mean():
    c = confusion([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
    expected = 2 * c.precision * c.recall / (c.precision + c.recall)
    assert c.f1 == pytest.approx(expected)


def test_nothing_flagged_gives_zero_not_an_error():
    c = confusion([0, 0, 1], [0, 0, 0])
    assert c.precision == 0.0
    assert c.recall == 0.0
    assert c.f1 == 0.0


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        confusion([1, 0], [1])


def test_total_is_the_sum_of_cells():
    c = Confusion(tp=3, fp=4, fn=5, tn=6)
    assert c.total == 18
