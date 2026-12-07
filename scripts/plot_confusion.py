"""Confusion matrix for the Naive Bayes spam filter on the held-out split.

Cells are shaded by ROW proportion, not by raw count. With 1,207 ham and 187
spam, shading by count would make every cell but one look empty and hide the
thing the plot exists to show. Row-normalising also puts recall on the figure
directly: it is the bottom-right percentage.

"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from spam_filter.counts import fit_counts
from spam_filter.data import load_sms_spam
from spam_filter.metrics import confusion
from spam_filter.model import MultinomialNaiveBayes
from spam_filter.split import SEED, train_test

ALPHA = 1.0
OUT = Path("figures/naive-bayes/confusion_matrix.png")

INK, MUTED, FAINT = "#191919", "#666666", "#cccccc"
RAMP = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#257de0", "#11365f"])

texts, labels = load_sms_spam()
X_train, X_test, y_train, y_test = train_test(texts, labels)
model = MultinomialNaiveBayes(fit_counts(X_train, y_train), alpha=ALPHA)
c = confusion(y_test, [model.predict(t) for t in X_test])

counts = [[c.tn, c.fp], [c.fn, c.tp]]
row_totals = [c.tn + c.fp, c.fn + c.tp]
shares = [[v / row_totals[i] for v in row] for i, row in enumerate(counts)]
row_names = ["actual ham", "actual spam"]

fig, ax = plt.subplots(figsize=(7.2, 5.4))
ax.imshow(shares, cmap=RAMP, vmin=0, vmax=1, aspect="auto")

for i in range(2):
    for j in range(2):
        on_dark = shares[i][j] > 0.55
        colour = "white" if on_dark else INK
        sub = "white" if on_dark else MUTED
        ax.text(j, i - 0.11, f"{counts[i][j]:,}", ha="center", va="center",
                fontsize=26, weight="bold", color=colour)
        ax.text(j, i + 0.14, f"{shares[i][j]:.1%} of {row_names[i].split()[1]}",
                ha="center", va="center", fontsize=10, color=sub)

ax.set_xticks([0, 1], ["predicted ham", "predicted spam"], fontsize=11)
ax.set_yticks([0, 1], row_names, fontsize=11)
ax.xaxis.set_label_position("top")
ax.xaxis.tick_top()
ax.tick_params(length=0, colors=INK)
for side in ax.spines:
    ax.spines[side].set_visible(False)
ax.set_xticks([0.5], minor=True)
ax.set_yticks([0.5], minor=True)
ax.grid(which="minor", color="white", lw=3)

ax.set_title(f"Naive Bayes on {c.total:,} held-out messages   "
             f"(seed {SEED}, alpha {ALPHA})",
             fontsize=12, color=INK, loc="left", pad=34)

fig.text(0.57, 0.055,
         f"accuracy {c.accuracy:.4f}      precision {c.precision:.4f}      "
         f"recall {c.recall:.4f}      F1 {c.f1:.4f}",
         ha="center", fontsize=10.5, color=INK)
fig.text(0.57, 0.012,
         f"{c.fp} legitimate messages lost to the spam folder;  "
         f"{c.fn} spam messages delivered",
         ha="center", fontsize=9.5, color=MUTED)

fig.subplots_adjust(top=0.84, bottom=0.17, left=0.17, right=0.97)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=150, facecolor="white")
print(f"wrote {OUT}")
print(f"  TN {c.tn}  FP {c.fp}  FN {c.fn}  TP {c.tp}")
