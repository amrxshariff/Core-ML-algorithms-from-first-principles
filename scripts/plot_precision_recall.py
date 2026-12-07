"""Precision against recall, sweeping the decision threshold.

The threshold swept is the LOG-ODDS MARGIN, log P(spam, msg) - log P(ham, msg),
not P(spam). 92.3% of test messages score beyond 0.99 or below 0.01, so a
probability threshold moving from 0.1 to 0.9 reorders almost nothing and yields
a curve of three points and a cliff. The margin spreads the same ordering over
hundreds of nats. margin > 0 reproduces predict() exactly.

Run: python -m scripts.plot_precision_recall
"""

from pathlib import Path

import matplotlib.pyplot as plt

from spam_filter.counts import fit_counts
from spam_filter.data import load_sms_spam
from spam_filter.metrics import confusion
from spam_filter.model import MultinomialNaiveBayes
from spam_filter.split import SEED, train_test

ALPHA = 1.0
OUT = Path("figures/naive-bayes/precision_recall.png")
CURVE, POINT = "#257de0", "#f47230"
INK, MUTED, FAINT = "#191919", "#666666", "#dddddd"

texts, labels = load_sms_spam()
X_train, X_test, y_train, y_test = train_test(texts, labels)
model = MultinomialNaiveBayes(fit_counts(X_train, y_train), alpha=ALPHA)


def margin(text):
    scores = model.log_scores(text)
    return scores[1] - scores[0]


margins = [margin(t) for t in X_test]
positives = sum(y_test)
prevalence = positives / len(y_test)

# Walk the messages from most to least spam-like. Every distinct margin is an
# achievable threshold, so this traces the curve exactly rather than sampling it.
order = sorted(range(len(X_test)), key=lambda i: -margins[i])
tp = fp = 0
recalls, precisions, thresholds = [], [], []
for i in order:
    if y_test[i] == 1:
        tp += 1
    else:
        fp += 1
    recalls.append(tp / positives)
    precisions.append(tp / (tp + fp))
    thresholds.append(margins[i])

average_precision = 0.0
previous_recall = 0.0
for r, p in zip(recalls, precisions):
    average_precision += (r - previous_recall) * p
    previous_recall = r

default = confusion(y_test, [1 if m > 0 else 0 for m in margins])

fig, ax = plt.subplots(figsize=(7.6, 6.0))
ax.plot(recalls, precisions, color=CURVE, lw=2, zorder=3)
ax.axhline(prevalence, color=MUTED, lw=1, ls="--")
ax.text(0.015, prevalence + 0.022, f"no-skill floor = prevalence {prevalence:.3f}",
        color=MUTED, fontsize=9)

ax.plot([default.recall], [default.precision], "o", color=POINT, ms=11,
        mec="white", mew=2, zorder=5)
ax.annotate(f"default threshold (margin > 0)\nprecision {default.precision:.3f}, "
            f"recall {default.recall:.3f}",
            (default.recall, default.precision), color=POINT, fontsize=10,
            xytext=(-168, -52), textcoords="offset points",
            arrowprops={"arrowstyle": "-", "color": POINT, "lw": 1})

for target in (0.93, 0.95):
    i = next(k for k, r in enumerate(recalls) if r >= target)
    ax.plot([recalls[i]], [precisions[i]], "o", color=CURVE, ms=6,
            mec="white", mew=1.5, zorder=4)
    ax.annotate(f"recall {recalls[i]:.2f}\nprecision {precisions[i]:.2f}",
                (recalls[i], precisions[i]), color=CURVE, fontsize=9,
                xytext=(10, 6), textcoords="offset points")

ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.05)
ax.set_xlabel("recall  (share of spam caught)")
ax.set_ylabel("precision  (share of flagged messages that are spam)")
ax.set_title(f"Precision against recall, sweeping the log-odds margin\n"
             f"{len(X_test):,} held-out messages, seed {SEED}, alpha {ALPHA}, "
             f"average precision {average_precision:.3f}",
             fontsize=12, color=INK, loc="left")
ax.grid(color=FAINT, lw=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(MUTED)
ax.tick_params(colors=MUTED, labelsize=9)

fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150, facecolor="white")
print(f"wrote {OUT}")
print(f"  average precision {average_precision:.6f}")
print(f"  default point: precision {default.precision:.4f}, recall {default.recall:.4f}")
