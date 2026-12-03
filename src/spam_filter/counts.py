# multinomial vs bernoulli - multi counts every instance, whereas bernoulli counts presence once per message

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from spam_filter.tokenise import tokenise


@dataclass(frozen=True)
class ClassCounts:
    """Sufficient statistics for multinomial Naive Bayes, from training data only."""

    vocabulary: tuple[str, ...]        # sorted; |V| is the Laplace denominator term
    doc_counts: dict[int, int]         # messages per class -> priors
    word_counts: dict[int, Counter]    # per class: token -> occurrences
    total_tokens: dict[int, int]       # per class: N_c, the denominator

    @property
    def V(self) -> int:
        return len(self.vocabulary)

    @property
    def n_docs(self) -> int:
        """Training messages seen, summed over classes."""
        return sum(self.doc_counts.values())

    @property
    def priors(self) -> dict[int, float]:
        """P(c) from the training labels alone.

        Unsmoothed: unlike the conditionals there is no zero to protect
        against, and MultinomialNB does not smooth its class prior either.

        Note these come from doc_counts, which came from fit_counts(X_train,
        y_train). Never recompute them from the full label set: the split is
        stratified, so the numbers would be identical and the leak invisible.
        """
        n = self.n_docs
        return {c: k / n for c, k in self.doc_counts.items()}

    @property
    def log_priors(self) -> dict[int, float]:
        """log P(c). Written as log(k) - log(n) to mirror
        MultinomialNB.class_log_prior_ exactly, for the parity test later."""
        n = self.n_docs
        return {c: math.log(k) - math.log(n) for c, k in self.doc_counts.items()}


def fit_counts(texts, labels) -> ClassCounts:
    doc_counts: Counter[int] = Counter()
    word_counts: dict[int, Counter] = {}

    for text, label in zip(texts, labels, strict=True):
        doc_counts[label] += 1
        word_counts.setdefault(label, Counter()).update(tokenise(text))

    vocabulary = tuple(sorted({w for c in word_counts.values() for w in c}))

    return ClassCounts(
        vocabulary=vocabulary,
        doc_counts=dict(doc_counts),
        word_counts=word_counts,
        total_tokens={c: sum(ctr.values()) for c, ctr in word_counts.items()},
    )