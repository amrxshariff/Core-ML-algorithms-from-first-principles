import math

import pytest

from spam_filter.counts import fit_counts
from spam_filter.data import DATASET_FILENAME, DEFAULT_DATA_DIR, load_sms_spam
from spam_filter.model import MultinomialNaiveBayes
from spam_filter.split import train_test

COUNTS = fit_counts(["free money", "call me"], [1, 0])   # V = 4, N_c = 2 each
ALPHAS = (0.01, 0.1, 1.0, 5.0, 100.0)

# Larger toy corpus for the unseen-word tests; COUNTS above is too small to
# hold a word that appears in one class only alongside a clear spam message.
TOY_TEXTS = ["free money now", "win cash prize", "see you tomorrow",
             "ok sounds good", "meeting at noon"]
TOY_LABELS = [1, 1, 0, 0, 0]
TOY_COUNTS = fit_counts(TOY_TEXTS, TOY_LABELS)
TOY_MODEL = MultinomialNaiveBayes(TOY_COUNTS, alpha=1.0)
HAM_ONLY = "tomorrow"


@pytest.mark.parametrize("alpha", ALPHAS)
def test_probabilities_sum_to_one(alpha):
    m = MultinomialNaiveBayes(COUNTS, alpha)
    for c in m.classes:
        probs = [math.exp(v) for v in m.log_prob_distribution(c).values()]
        assert math.fsum(probs) == pytest.approx(1.0, abs=1e-12)


@pytest.fixture(scope="module")
def real_counts():
    texts, labels = load_sms_spam()
    X_train, _, y_train, _ = train_test(texts, labels)
    return fit_counts(X_train, y_train)


@pytest.mark.skipif(
    not (DEFAULT_DATA_DIR / DATASET_FILENAME).exists(),
    reason="real corpus not cached locally; run python -m spam_filter.data to fetch it",
)
@pytest.mark.parametrize("alpha", ALPHAS)
def test_probabilities_sum_to_one_real_corpus(real_counts, alpha):
    """8,221 terms per class, where accumulation error would actually show.

    Plain sum() drifts to ~1e-13 here; fsum stays within ~2e-15 (a few ULP --
    fsum adds exactly, so what remains is each exp() term's own rounding).
    """
    m = MultinomialNaiveBayes(real_counts, alpha)
    for c in m.classes:
        probs = [math.exp(v) for v in m.log_prob_distribution(c).values()]
        assert math.fsum(probs) == pytest.approx(1.0, abs=1e-12)


def test_matches_hand_arithmetic():
    m = MultinomialNaiveBayes(COUNTS, alpha=1.0)
    assert math.exp(m.log_prob("free", 1)) == pytest.approx(2 / 6)   # (1+1)/(2+4)
    assert math.exp(m.log_prob("call", 1)) == pytest.approx(1 / 6)   # (0+1)/(2+4)


def test_unseen_in_class_is_small_but_finite():
    m = MultinomialNaiveBayes(COUNTS, alpha=1.0)
    v = m.log_prob("call", 1)
    assert math.isfinite(v)
    assert v < m.log_prob("free", 1)


def test_large_alpha_flattens_toward_uniform():
    m = MultinomialNaiveBayes(COUNTS, alpha=10_000)
    for p in m.log_prob_distribution(1).values():
        assert math.exp(p) == pytest.approx(1 / COUNTS.V, abs=1e-3)


def test_alpha_must_be_positive():
    with pytest.raises(ValueError):
        MultinomialNaiveBayes(COUNTS, alpha=0)


def test_oov_word_is_rejected_not_defaulted():
    m = MultinomialNaiveBayes(COUNTS, alpha=1.0)
    assert "lottery" not in m
    with pytest.raises(KeyError):
        m.log_prob("lottery", 1)


def test_unseen_word_preconditions():
    """Guards the fixture: if the toy corpus changes, fail here with a clear
    reason rather than making the tests below silently vacuous."""
    assert HAM_ONLY in TOY_MODEL
    assert TOY_COUNTS.word_counts[1][HAM_ONLY] == 0
    assert TOY_COUNTS.word_counts[0][HAM_ONLY] > 0


def test_unseen_word_does_not_zero():
    """The MLE this smoothing replaces would be exactly zero, and log(0) = -inf."""
    assert TOY_COUNTS.word_counts[1][HAM_ONLY] / TOY_COUNTS.total_tokens[1] == 0.0

    lp = TOY_MODEL.log_prob(HAM_ONLY, 1)
    assert math.isfinite(lp)
    assert math.exp(lp) > 0.0

    scores = TOY_MODEL.log_scores(f"free cash prize {HAM_ONLY}")
    assert all(math.isfinite(v) for v in scores.values())


def test_unseen_word_does_not_veto_the_class():
    """Unsmoothed, one ham-only word makes any message certainly-not-spam."""
    assert TOY_MODEL.predict("free cash prize now") == 1
    assert TOY_MODEL.predict(f"free cash prize now {HAM_ONLY}") == 1


def test_every_vocabulary_word_is_finite_in_every_class():
    for c in TOY_MODEL.classes:
        for w in TOY_COUNTS.vocabulary:
            assert math.isfinite(TOY_MODEL.log_prob(w, c))


@pytest.mark.skipif(
    not (DEFAULT_DATA_DIR / DATASET_FILENAME).exists(),
    reason="real corpus not cached locally; run python -m spam_filter.data to fetch it",
)
def test_unseen_word_does_not_zero_real_corpus(real_counts):
    m = MultinomialNaiveBayes(real_counts, alpha=1.0)
    ham_only = [w for w in real_counts.vocabulary
                if real_counts.word_counts[1][w] == 0][:50]
    assert ham_only, "expected words with zero spam count"
    for w in ham_only:
        assert math.exp(m.log_prob(w, 1)) > 0.0
