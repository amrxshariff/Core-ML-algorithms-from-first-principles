"""Log space is a correct reformulation, not just a safer one."""

import math

import pytest

from spam_filter.counts import fit_counts
from spam_filter.model import MultinomialNaiveBayes

TEXTS = ["free money now", "win cash prize", "see you tomorrow",
         "ok sounds good", "meeting at noon"]
LABELS = [1, 1, 0, 0, 0]
COUNTS = fit_counts(TEXTS, LABELS)
MODEL = MultinomialNaiveBayes(COUNTS, alpha=1.0)


@pytest.mark.parametrize("text", ["free", "free cash", "win cash prize", "see you"])
def test_log_space_matches_small_case(text):
    naive = MODEL.naive_product_scores(text)
    assert all(v > 0.0 for v in naive.values()), "precondition: no underflow"
    logs = MODEL.log_scores(text)
    for c in MODEL.classes:
        assert math.exp(logs[c]) == pytest.approx(naive[c], rel=1e-12)
    assert MODEL.predict_naive(text) == MODEL.predict(text)


def test_ratio_matches_too():
    text = "win cash prize"
    naive = MODEL.naive_product_scores(text)
    logs = MODEL.log_scores(text)
    assert math.log(naive[1] / naive[0]) == pytest.approx(logs[1] - logs[0], rel=1e-12)


def test_naive_product_underflows_where_log_space_does_not():
    long_text = " ".join(["free"] * 1000)
    naive = MODEL.naive_product_scores(long_text)
    assert all(v == 0.0 for v in naive.values())
    logs = MODEL.log_scores(long_text)
    assert all(math.isfinite(v) for v in logs.values())
