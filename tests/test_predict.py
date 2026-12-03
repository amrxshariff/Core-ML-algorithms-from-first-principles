import math

import pytest

from spam_filter.counts import fit_counts
from spam_filter.data import DATASET_FILENAME, DEFAULT_DATA_DIR, load_sms_spam
from spam_filter.model import MultinomialNaiveBayes
from spam_filter.split import train_test

TEXTS = ["free money now", "win cash prize", "see you tomorrow",
         "ok sounds good", "meeting at noon"]
LABELS = [1, 1, 0, 0, 0]
MODEL = MultinomialNaiveBayes(fit_counts(TEXTS, LABELS), alpha=1.0)


def test_obvious_cases():
    assert MODEL.predict("free cash prize now") == 1
    assert MODEL.predict("see you at the meeting tomorrow") == 0


def test_empty_message_falls_back_to_prior():
    assert MODEL.predict("") == 0           # 3 ham vs 2 spam


def test_all_oov_message_falls_back_to_prior():
    assert MODEL.predict("zzzz qqqq") == 0  # no tokens survive filtering


def test_repeated_words_count_multinomially():
    base = MODEL.log_scores("")
    one = MODEL.log_scores("free")
    three = MODEL.log_scores("free free free")
    for c in MODEL.classes:
        assert three[c] - base[c] == pytest.approx(3 * (one[c] - base[c]))


def test_log_space_survives_a_long_message():
    long_text = " ".join(["free"] * 2000)
    scores = MODEL.log_scores(long_text)
    assert all(math.isfinite(v) for v in scores.values())
    assert MODEL.predict(long_text) in MODEL.classes


def test_tie_breaks_to_lowest_class_label():
    m = MultinomialNaiveBayes(fit_counts(["a", "b"], [0, 1]), alpha=1.0)
    assert m.predict("") == 0


@pytest.mark.skipif(
    not (DEFAULT_DATA_DIR / DATASET_FILENAME).exists(),
    reason="real corpus not cached locally; run python -m spam_filter.data to fetch it",
)
def test_smoke_real_corpus():
    """End-to-end on the real split. Catches gross breakage, not small regressions.

    Seed 42 gives accuracy 0.9806 with 170 of 1394 predicted spam (187 true).
    Always predicting ham scores 0.866 and a flipped label scores near 0.02, so
    0.95 rules out the degenerate failures without tracking the exact figure.
    Skips rather than downloads, so CI and the pre-push hook stay offline.
    """
    texts, labels = load_sms_spam()
    X_train, X_test, y_train, y_test = train_test(texts, labels)
    model = MultinomialNaiveBayes(fit_counts(X_train, y_train), alpha=1.0)

    preds = [model.predict(t) for t in X_test]
    acc = sum(p == y for p, y in zip(preds, y_test, strict=True)) / len(y_test)
    summary = f"accuracy {acc:.4f}  predicted spam {sum(preds)} of {len(preds)}"

    assert acc >= 0.95, summary
    assert abs(sum(preds) - sum(y_test)) <= 0.25 * sum(y_test), summary


@pytest.mark.skipif(
    not (DEFAULT_DATA_DIR / DATASET_FILENAME).exists(),
    reason="real corpus not cached locally; run python -m spam_filter.data to fetch it",
)
def test_readme_worked_example():
    """Guards the numbers quoted in the README. If the seed, tokeniser or
    alpha changes, this fails instead of the README quietly going stale."""
    texts, labels = load_sms_spam()
    X_train, _, y_train, _ = train_test(texts, labels)
    m = MultinomialNaiveBayes(fit_counts(X_train, y_train), alpha=1.0)
    s = m.log_scores("No b4 Thursday")
    assert s[1] - s[0] == pytest.approx(-2.442671, abs=1e-6)
    assert m.predict("No b4 Thursday") == 0


@pytest.mark.skipif(
    not (DEFAULT_DATA_DIR / DATASET_FILENAME).exists(),
    reason="real corpus not cached locally; run python -m spam_filter.data to fetch it",
)
def test_recorded_underflow_values():
    """Guards the figures quoted in the README's underflow section."""
    texts, labels = load_sms_spam()
    X_train, X_test, y_train, y_test = train_test(texts, labels)
    m = MultinomialNaiveBayes(fit_counts(X_train, y_train), alpha=1.0)
    msg = " ".join([t for t, y in zip(X_test, y_test) if y == 1][:6])
    assert all(v == 0.0 for v in m.naive_product_scores(msg).values())
    assert m.log_scores(msg)[1] == pytest.approx(-875.165208, abs=1e-5)
    assert m.predict_naive(msg) == 0
    assert m.predict(msg) == 1


def test_probabilities_sum_to_one():
    for text in ["free money", "see you tomorrow", "", "zzzz"]:
        assert sum(MODEL.predict_proba(text).values()) == pytest.approx(1.0)


def test_argmax_agrees_with_predict():
    for text in ["free cash prize", "meeting at noon", ""]:
        probs = MODEL.predict_proba(text)
        assert max(MODEL.classes, key=lambda c: probs[c]) == MODEL.predict(text)


def test_log_sum_exp_survives_scores_that_underflow():
    long_text = " ".join(["free"] * 1000)
    scores = MODEL.log_scores(long_text)
    assert all(math.exp(s) == 0.0 for s in scores.values())    # naive route: 0/0
    probs = MODEL.predict_proba(long_text)
    assert sum(probs.values()) == pytest.approx(1.0)
    assert all(math.isfinite(p) for p in probs.values())


def test_log_probabilities_are_non_positive():
    for lp in MODEL.predict_log_proba("free money now").values():
        assert lp <= 0.0


def test_more_spam_evidence_raises_p_spam():
    assert MODEL.predict_proba("free money")[1] > MODEL.predict_proba("free")[1]


# Test_log_space_survives_a_long_message is underflow since each of the 2000 tokens contribute a probability less
# than 0.1, naive product would be 1e-308 of which log version would bring to much more readable negative hundreds