from __future__ import annotations

import math

from spam_filter.counts import ClassCounts
from spam_filter.tokenise import tokenise


class MultinomialNaiveBayes:
    """Multinomial Naive Bayes with Laplace (add-alpha) smoothing.

        P(w | c) = (count(w, c) + alpha) / (N_c + alpha * V)

    Everything is returned as a natural log. predict sums these rather than
    multiplying probabilities, because a product of a few hundred values
    around 1e-5 underflows float64 to exactly zero.

    Note every vocabulary word with zero count in class c shares one value,
    log(alpha) - log(N_c + alpha*V) = the smoothing floor for that class.
    """

    def __init__(self, counts: ClassCounts, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError(f"alpha must be positive, got {alpha!r}")
        self.counts = counts
        self.alpha = alpha
        self._vocab = set(counts.vocabulary)
        self._log_denominator = {
            c: math.log(n + alpha * counts.V) for c, n in counts.total_tokens.items()
        }
        self._log_priors = counts.log_priors

    @property
    def classes(self) -> list[int]:
        return sorted(self.counts.doc_counts)

    def __contains__(self, word: str) -> bool:
        return word in self._vocab

    def log_prob(self, word: str, c: int) -> float:
        """log P(word | c). Raises for words outside the training vocabulary."""
        if word not in self._vocab:
            raise KeyError(f"{word!r} is not in the training vocabulary")
        k = self.counts.word_counts[c][word]
        return math.log(k + self.alpha) - self._log_denominator[c]

    def log_prob_distribution(self, c: int) -> dict[str, float]:
        """log P(w | c) for every w in the vocabulary."""
        return {w: self.log_prob(w, c) for w in self.counts.vocabulary}

    def log_scores(self, text: str) -> dict[int, float]:
        """log P(c) + sum over tokens of log P(w | c), one score per class.

        These are joint log-probabilities log P(c, message) up to two shared
        constants: the multinomial coefficient, and log P(message). Both are
        identical across classes, so they cancel in any comparison. predict
        only needs the differences; predict_proba recovers the normaliser.

        Tokens outside the training vocabulary are dropped, not smoothed --
        they have no column, and scoring them at both classes' floors would
        add +1.02 nats toward spam per token for no reason.
        """
        tokens = [w for w in tokenise(text) if w in self._vocab]
        return {
            c: self._log_priors[c] + sum(self.log_prob(w, c) for w in tokens)
            for c in self.classes
        }

    def predict(self, text: str) -> int:
        """The highest-scoring class. Ties go to the lowest class label."""
        scores = self.log_scores(text)
        return max(self.classes, key=lambda c: scores[c])

    def predict_log_proba(self, text: str) -> dict[int, float]:
        """log P(c | message), normalised via log-sum-exp.

        Normalising in probability space fails: the highest-scoring class falls
        below -955 on this split, and exp() underflows to zero below about -745,
        giving 0/0. (Only the winner matters -- a losing score that underflows
        just yields a valid 1.0/0.0 split.)
        Subtracting the max first is algebraically identity -- softmax is
        shift-invariant -- and keeps the largest term at exp(0) = 1.
        """
        scores = self.log_scores(text)
        highest = max(scores.values())
        log_total = highest + math.log(
            sum(math.exp(s - highest) for s in scores.values())
        )
        return {c: s - log_total for c, s in scores.items()}

    def predict_proba(self, text: str) -> dict[int, float]:
        """P(c | message). Correctly ordered, badly calibrated."""
        return {c: math.exp(lp) for c, lp in self.predict_log_proba(text).items()}

    def naive_product_scores(self, text: str) -> dict[int, float]:
        """P(c) * prod P(w|c), multiplied in probability space.

        DELIBERATELY NOT USED by predict. It exists to demonstrate why log
        space is necessary: past roughly 100 tokens every score underflows
        to exactly 0.0 and the comparison becomes meaningless.

        Computed from the counts directly rather than by exponentiating
        log_prob, so comparing this against log_scores exercises two
        independent arithmetic paths rather than checking exp(log(x)) == x.
        """
        tokens = [w for w in tokenise(text) if w in self._vocab]
        scores = {}
        for c in self.classes:
            denominator = self.counts.total_tokens[c] + self.alpha * self.counts.V
            score = self.counts.doc_counts[c] / self.counts.n_docs
            for w in tokens:
                score *= (self.counts.word_counts[c][w] + self.alpha) / denominator
            scores[c] = score
        return scores

    def predict_naive(self, text: str) -> int:
        """predict via the product route. Returns ham for any sufficiently
        long message: all scores are 0.0, and the tie-break takes the lowest
        class label. The failure is silent and systematically biased."""
        scores = self.naive_product_scores(text)
        return max(self.classes, key=lambda c: scores[c])


# log scores ensures that the scores stay as sums of logs from the prior through to the argmax. 
# Comparing logs gives the same answer as comparing probabilities. Repeated tokens are added repeatedly, for example 3 occurences 
# of "free" contibute 3*log P(free|spam) which assumes multinomial assumption is working. OOV (out of vocabulary) tokens 
# are filtered before scoring. Self.classes is sorted and max returns the first maximal element so a tie goes to
# class 0.The "roughly 100 tokens" docstring claim holds on the real test split: the shortest 
# message whose scores underflow has 95 tokens, and the longest that doesn't has 87.
# The bias doesn't show on real data. predict_naive and predict agree on all 1,394 test messages. 
# Only 3 messages underflow, and all are ham, which is also what the ham-favouring tie-break picks. 
# So "systematically biased" is true in principle but costs no accuracy on this split.

