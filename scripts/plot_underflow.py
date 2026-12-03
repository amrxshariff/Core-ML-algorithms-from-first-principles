"""How the probability-space product degrades as a message gets longer.

Two panels sharing an x-axis (copies of one word):
  top    - log10 of each class score against float64's two floors
  bottom - how many significant bits the stored value actually retains

The top panel plots values computed in LOG space, so the lines continue
past the point where the product itself can no longer be stored. The
bottom panel shows what the stored product is doing over the same range.

Run: python -m scripts.plot_underflow
"""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

from spam_filter.counts import fit_counts
from spam_filter.data import load_sms_spam
from spam_filter.model import MultinomialNaiveBayes
from spam_filter.split import train_test

WORD = "free"
MAX_N = 170
OUT = Path("figures/naive-bayes/underflow_degradation.png")

SMALLEST_NORMAL = sys.float_info.min
SMALLEST_SUBNORMAL = sys.float_info.min * sys.float_info.epsilon
L_NORMAL = math.log10(SMALLEST_NORMAL)
L_SUBNORMAL = math.log10(SMALLEST_SUBNORMAL)

HAM, SPAM = "#257de0", "#f47230"
INK, MUTED, FAINT = "#191919", "#666666", "#cccccc"


def significant_bits(x):
    """Bits of significand retained: 53 while normal, fewer once subnormal."""
    if x == 0.0:
        return 0
    if x >= SMALLEST_NORMAL:
        return 53
    return max(0, math.floor(math.log2(x)) + 1075)


texts, labels = load_sms_spam()
X_train, _, y_train, _ = train_test(texts, labels)
model = MultinomialNaiveBayes(fit_counts(X_train, y_train), alpha=1.0)

log10_prior = {c: model.counts.log_priors[c] / math.log(10) for c in model.classes}
log10_theta = {c: model.log_prob(WORD, c) / math.log(10) for c in model.classes}

ns = list(range(1, MAX_N + 1))
exact = {c: [log10_prior[c] + n * log10_theta[c] for n in ns] for c in model.classes}
bits = {c: [] for c in model.classes}
for n in ns:
    stored = model.naive_product_scores(" ".join([WORD] * n))
    for c in model.classes:
        bits[c].append(significant_bits(stored[c]))

dead = {c: next(n for n, b in zip(ns, bits[c]) if b == 0) for c in model.classes}
both_dead = max(dead.values())

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
)

ax1.axhspan(L_SUBNORMAL, L_NORMAL, color="#f2a600", alpha=0.12, lw=0)
ax1.axhspan(-345, L_SUBNORMAL, color="#ec4647", alpha=0.10, lw=0)
ax1.axhline(L_NORMAL, color=MUTED, lw=0.8, ls="--")
ax1.axhline(L_SUBNORMAL, color=MUTED, lw=0.8, ls="--")
ax1.text(2, L_NORMAL + 7, "smallest normal  2.2e-308", color=MUTED, fontsize=8)
ax1.text(2, L_SUBNORMAL - 13, "smallest subnormal  4.9e-324", color=MUTED, fontsize=8)
ax1.text(MAX_N - 3, (L_NORMAL + L_SUBNORMAL) / 2, "subnormal",
         color="#8a6000", fontsize=8, ha="right", va="center")
ax1.text(MAX_N - 3, -337, "stored as exactly 0.0", color="#a32d2d",
         fontsize=8, ha="right", va="center")

for c, colour, name in ((0, HAM, "ham"), (1, SPAM, "spam")):
    ax1.plot(ns, exact[c], color=colour, lw=2, label=name, zorder=3)
    ax1.annotate(name, (34, exact[c][33]), color=colour, fontsize=10, weight="bold",
                 xytext=(6, 7), textcoords="offset points")
    ax1.plot([dead[c]], [exact[c][dead[c] - 1]], "o", color=colour, ms=8,
             mec="white", mew=1.5, zorder=5)

ax1.axvline(both_dead, color=MUTED, lw=1, ls=":")
ax1.annotate(f"both 0.0 from n={both_dead}\nverdict flips spam to ham",
             (both_dead, -45), color=INK, fontsize=9, ha="right",
             xytext=(-8, 0), textcoords="offset points")

ax1.set_ylim(-345, 15)
ax1.set_ylabel("log10 of class score")
ax1.set_title(f'Underflow of the naive product: "{WORD}" repeated n times',
              fontsize=12, color=INK, loc="left")

for c, colour, name in ((0, HAM, "ham"), (1, SPAM, "spam")):
    ax2.step(ns, bits[c], where="post", color=colour, lw=2, label=name)
ax2.axvline(both_dead, color=MUTED, lw=1, ls=":")
ax2.set_ylim(-3, 58)
ax2.set_xlim(0, MAX_N)
ax2.set_xlabel("n  (copies of the word in the message)")
ax2.set_ylabel("significant bits\nretained")
ax2.annotate("full precision: 53 bits", (6, 48), color=MUTED, fontsize=8)
for c, colour in ((0, HAM), (1, SPAM)):
    ax2.text(dead[c] - 11, 30, f"n={dead[c]}", color=colour, fontsize=9,
             ha="right", weight="bold")

for ax in (ax1, ax2):
    ax.grid(axis="y", color=FAINT, lw=0.6)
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
print(f"  ham unstorable from n={dead[0]}, spam from n={dead[1]}, both from n={both_dead}")
