"""Binary classification metrics, derived from a confusion count.

Spam (label 1) is the positive class throughout. Precision and recall are
asymmetric, so that convention has to be stated rather than assumed: swapping
it turns 0.97 precision into 0.98 and means something entirely different.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Confusion:
    """Counts with the costs spelled out, because the names alone hide them."""

    tp: int  # flagged spam, was spam
    fp: int  # flagged spam, was ham   -- a real message lost to the spam folder
    fn: int  # passed as ham, was spam -- spam reaching the inbox
    tn: int  # passed as ham, was ham

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total

    @property
    def precision(self) -> float:
        """Of the messages flagged as spam, the fraction that really were.

        Zero when nothing was flagged, matching sklearn's zero_division=0.
        This is not academic: a strict enough threshold flags nothing, and the
        precision-recall sweep walks straight into it.
        """
        flagged = self.tp + self.fp
        return self.tp / flagged if flagged else 0.0

    @property
    def recall(self) -> float:
        """Of the spam that existed, the fraction caught."""
        actual = self.tp + self.fn
        return self.tp / actual if actual else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall.

        Written as 2TP / (2TP + FP + FN), which is algebraically identical to
        2PR / (P + R) but needs only one division, so it cannot produce a
        second 0/0 when precision and recall are both zero.
        """
        denominator = 2 * self.tp + self.fp + self.fn
        return 2 * self.tp / denominator if denominator else 0.0


def confusion(y_true, y_pred, positive: int = 1) -> Confusion:
    """Tally predictions against truth. Raises if the two differ in length."""
    tp = fp = fn = tn = 0
    for truth, pred in zip(y_true, y_pred, strict=True):
        if pred == positive:
            if truth == positive:
                tp += 1
            else:
                fp += 1
        elif truth == positive:
            fn += 1
        else:
            tn += 1
    return Confusion(tp=tp, fp=fp, fn=fn, tn=tn)
