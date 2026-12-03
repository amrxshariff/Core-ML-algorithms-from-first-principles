"""Parity with sklearn's MultinomialNB on the same counts and alpha."""

from collections import Counter

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.naive_bayes import MultinomialNB

from spam_filter.counts import fit_counts
from spam_filter.data import DATASET_FILENAME, DEFAULT_DATA_DIR, load_sms_spam
from spam_filter.model import MultinomialNaiveBayes
from spam_filter.split import train_test
from spam_filter.tokenise import tokenise

ALPHAS = (0.1, 1.0, 5.0)

TOY_TEXTS = ["free money now claim", "win cash free entry", "cheap meds free trial",
             "are we meeting tomorrow", "ok see you then", "lunch at noon tomorrow",
             "call me when you can", "the meeting moved to friday"]
TOY_LABELS = [1, 1, 1, 0, 0, 0, 0, 0]


def _doc_term_matrix(texts, vocabulary):
    """Counts over the given vocabulary, in its order. Tokens outside it are
    dropped -- which is exactly what CountVectorizer does with words unseen
    at fit time, and what log_scores does via its `if w in self._vocab` filter."""
    index = {w: i for i, w in enumerate(vocabulary)}
    rows, cols, vals = [], [], []
    for r, text in enumerate(texts):
        for w, k in Counter(w for w in tokenise(text) if w in index).items():
            rows.append(r)
            cols.append(index[w])
            vals.append(k)
    return csr_matrix((vals, (rows, cols)),
                      shape=(len(texts), len(index)), dtype=np.int64)


def _compare(counts, train_texts, train_labels, test_texts, alpha):
    mine = MultinomialNaiveBayes(counts, alpha)
    sk = MultinomialNB(alpha=alpha).fit(
        _doc_term_matrix(train_texts, counts.vocabulary), np.asarray(train_labels)
    )

    assert np.allclose(sk.class_log_prior_,
                       [counts.log_priors[c] for c in mine.classes])
    assert np.allclose(sk.feature_log_prob_,
                       [[mine.log_prob(w, c) for w in counts.vocabulary]
                        for c in mine.classes])
    assert list(sk.predict(_doc_term_matrix(test_texts, counts.vocabulary))) == \
           [mine.predict(t) for t in test_texts]


@pytest.mark.parametrize("alpha", ALPHAS)
def test_matches_sklearn(alpha):
    counts = fit_counts(TOY_TEXTS, TOY_LABELS)
    _compare(counts, TOY_TEXTS, TOY_LABELS, TOY_TEXTS, alpha)


@pytest.mark.skipif(
    not (DEFAULT_DATA_DIR / DATASET_FILENAME).exists(),
    reason="real corpus not cached locally; run python -m spam_filter.data to fetch it",
)
@pytest.mark.parametrize("alpha", ALPHAS)
def test_matches_sklearn_real_corpus(alpha):
    """All 1394 test predictions and all 8221x2 conditionals, at three alphas."""
    texts, labels = load_sms_spam()
    X_train, X_test, y_train, _ = train_test(texts, labels)
    _compare(fit_counts(X_train, y_train), X_train, y_train, X_test, alpha)
