"""Find test messages small enough to score by hand.

Criteria: exactly three tokens after tokenising, none out of vocabulary, so
nothing silently vanishes between the paper calculation and the code.
"""

from spam_filter.counts import fit_counts
from spam_filter.data import load_sms_spam
from spam_filter.model import MultinomialNaiveBayes
from spam_filter.split import train_test
from spam_filter.tokenise import tokenise

texts, labels = load_sms_spam()
X_train, X_test, y_train, y_test = train_test(texts, labels)
counts = fit_counts(X_train, y_train)
model = MultinomialNaiveBayes(counts, alpha=1.0)
vocab = set(counts.vocabulary)

cands = []
for t, y in zip(X_test, y_test):
    toks = [w for w in tokenise(t) if w in vocab]
    if len(toks) == 3 and len(tokenise(t)) == 3:
        s = model.log_scores(t)
        cands.append((y, model.predict(t), s[1] - s[0], t, toks))

n_spam = sum(c[0] for c in cands)
n_wrong = sum(c[0] != c[1] for c in cands)
print(f"{len(cands)} candidates  (spam {n_spam}, misclassified {n_wrong})")
print(f"doc_counts {counts.doc_counts}  N_c {counts.total_tokens}  V {counts.V}\n")

# Misclassified first, then spam before ham, then by margin.
for y, p, _, t, toks in sorted(cands, key=lambda c: (c[0] == c[1], -c[0], c[2])):
    k = "  ".join(
        f"{w}(ham {counts.word_counts[0][w]}, spam {counts.word_counts[1][w]})" for w in toks
    )
    flag = "WRONG " if y != p else "      "
    print(f"{flag}y={y} pred={p}  {t!r:38}  {k}")
