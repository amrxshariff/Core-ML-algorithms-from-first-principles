"""Accuracy, precision, recall and F1 on the held-out test split.

Reported against the majority-class baseline, because at 13.4% spam the
headline accuracy is mostly a restatement of the class balance.

Run: python -m scripts.evaluate
"""

from spam_filter.counts import fit_counts
from spam_filter.data import load_sms_spam
from spam_filter.metrics import confusion
from spam_filter.model import MultinomialNaiveBayes
from spam_filter.split import SEED, TEST_SIZE, train_test

ALPHA = 1.0

texts, labels = load_sms_spam()
X_train, X_test, y_train, y_test = train_test(texts, labels)
model = MultinomialNaiveBayes(fit_counts(X_train, y_train), alpha=ALPHA)

predicted = [model.predict(t) for t in X_test]
nb = confusion(y_test, predicted)
baseline = confusion(y_test, [0] * len(y_test))

print(f"seed={SEED}  test_size={TEST_SIZE}  alpha={ALPHA}  positive class = spam")
print(f"test set: {nb.total:,} messages, {nb.tp + nb.fn} spam "
      f"({(nb.tp + nb.fn) / nb.total:.1%})")

print("\nCONFUSION MATRIX")
print("                  predicted ham   predicted spam")
print(f"  actual ham      {nb.tn:>13,}   {nb.fp:>14,}")
print(f"  actual spam     {nb.fn:>13,}   {nb.tp:>14,}")

print("\nMETRICS")
print(f"  {'':<12}{'Naive Bayes':>13}{'majority baseline':>20}")
for name in ("accuracy", "precision", "recall", "f1"):
    print(f"  {name:<12}{getattr(nb, name):>13.4f}{getattr(baseline, name):>20.4f}")

print("\nWHAT THE ERRORS COST")
print(f"  {nb.fp} legitimate messages sent to the spam folder")
print(f"  {nb.fn} spam messages delivered to the inbox")
