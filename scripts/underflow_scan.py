"""At what message length does the probability-space product hit exactly 0.0?

Three measurements:
  1. Controlled: repeat one word n times, so every factor is the same theta.
  2. Real: which test messages actually underflow, and where the boundary sits.
  3. Estimate: n_zero ~ 324 / |log10(geometric mean theta)|, checked against 2.
"""

import math
import statistics
import sys

from spam_filter.counts import fit_counts
from spam_filter.data import load_sms_spam
from spam_filter.model import MultinomialNaiveBayes
from spam_filter.split import train_test
from spam_filter.tokenise import tokenise

ZERO_EXPONENT = -math.log10(sys.float_info.min * sys.float_info.epsilon)  # ~323.3


def first_zero_length(model, word, limit=1200, every_class=True):
    """Smallest n for which every class score (or, with every_class=False,
    any class score) of n copies of `word` is 0.0."""
    test = all if every_class else any
    for n in range(1, limit):
        if test(v == 0.0 for v in model.naive_product_scores(" ".join([word] * n)).values()):
            return n
    return None


texts, labels = load_sms_spam()
X_train, X_test, y_train, y_test = train_test(texts, labels)
model = MultinomialNaiveBayes(fit_counts(X_train, y_train), alpha=1.0)

print("float64 smallest normal    :", sys.float_info.min)
print("float64 smallest subnormal :", sys.float_info.min * sys.float_info.epsilon)

print("\nCONTROLLED: one word repeated n times")
print(f"  {'word':<10} {'P(w|ham)':>9} {'P(w|spam)':>10} {'first hits 0':>13} {'both hit 0':>11}")
for word in ("you", "call", "free", "thursday"):
    print(f"  {word:<10} {math.exp(model.log_prob(word, 0)):>9.2e} "
          f"{math.exp(model.log_prob(word, 1)):>10.2e} "
          f"{first_zero_length(model, word, every_class=False):>13} "
          f"{first_zero_length(model, word):>11}")

print("\nREAL TEST MESSAGES (length = in-vocabulary tokens)")
rows = []
for t in X_test:
    toks = [w for w in tokenise(t) if w in model]
    naive = model.naive_product_scores(t)
    rows.append((len(toks), toks, naive, model.log_scores(t)))
underflow = [r for r in rows if all(v == 0.0 for v in r[2].values())]
print(f"  longest message with no underflow  : {max(r[0] for r in rows if 0.0 not in r[2].values())}")
print(f"  shortest message with any underflow: {min(r[0] for r in rows if 0.0 in r[2].values())}")
print(f"  messages where every score is 0.0  : {sorted(r[0] for r in underflow)}")

print("\nESTIMATE n_zero = 324 / |log10(geometric mean theta)|, using the winning class")
for n, toks, _, logs in sorted(underflow, key=lambda r: r[0]):
    c = max(logs, key=logs.get)  # the larger score is the last to reach zero
    mean_log10_theta = sum(model.log_prob(w, c) for w in toks) / n / math.log(10)
    print(f"  actual {n:>3} tokens   predicted threshold {ZERO_EXPONENT / -mean_log10_theta:>5.0f}")

print("\nWHOLE VOCABULARY: closed-form threshold for every word")
print("  n_zero(w, c) = (323.3 - |log10 prior_c|) / |log10 P(w|c)|, 'both' takes the max over classes")


def percentile(data, p):
    return sorted(data)[int(p * len(data))]


first_zero, both_zero = [], []
for w in model.counts.vocabulary:
    ns = []
    for c in model.classes:
        log10_theta = model.log_prob(w, c) / math.log(10)
        log10_prior = abs(model.counts.log_priors[c] / math.log(10))
        ns.append((ZERO_EXPONENT - log10_prior) / -log10_theta)
    first_zero.append(min(ns))
    both_zero.append(max(ns))

gaps = [b - f for b, f in zip(both_zero, first_zero)]
hapax = [b for w, b in zip(model.counts.vocabulary, both_zero)
         if model.counts.word_counts[0][w] + model.counts.word_counts[1][w] == 1]

print(f"  words                   : {len(both_zero):,}")
print(f"  both hit 0 at n         : min {min(both_zero):.0f}  p10 {percentile(both_zero, 0.10):.0f}  "
      f"median {statistics.median(both_zero):.0f}  p90 {percentile(both_zero, 0.90):.0f}  "
      f"max {max(both_zero):.0f}")
print(f"  gap (both - first)      : median {statistics.median(gaps):.0f}  max {max(gaps):.0f}")
print(f"  words seen exactly once : {len(hapax):,} ({len(hapax) / len(both_zero):.0%}), "
      f"median n {statistics.median(hapax):.0f}")

print("\nONE MESSAGE RECORDED IN FULL")
real = next(t for t in X_test
            if all(v == 0.0 for v in model.naive_product_scores(t).values()))
constructed = " ".join([t for t, y in zip(X_test, y_test) if y == 1][:6])

for label, msg in (("real (ham, from test split)", real),
                   ("constructed (six spam messages joined)", constructed)):
    n_tokens = len([w for w in tokenise(msg) if w in model])
    naive, logs = model.naive_product_scores(msg), model.log_scores(msg)
    print(f"\n  {label} - {n_tokens} in-vocabulary tokens")
    print(f"    {msg[:58]!r}...")
    for c, name in ((0, "ham"), (1, "spam")):
        print(f"      {name:>4}:  naive product = {naive[c]!r:<5}"
              f"   log space = {logs[c]:12.6f} nats = 1e{logs[c] / math.log(10):.1f}")
    print(f"      predict_naive = {model.predict_naive(msg)}   "
          f"predict = {model.predict(msg)}   margin = {logs[1] - logs[0]:+.3f} nats")




#Overflow is running off the top — a result too large to represent, which becomes inf. 
# Underflow is running off the bottom — a result too close to zero, which first loses precision and then 
# becomes exactly 0.0.

#Why multiplying probabilities underflows: Every probability is at most 1, so every multiplication makes the 
# product smaller. There is no way back up. Multiply a hundred numbers around 1e-4 and you get 1e-400, which 
# is four hundred orders of magnitude of shrinkage against a floor that only tolerates 324.
# Summing logs doesn't have this problem, and the reason is worth seeing clearly. log(1e-4) ≈ −9.2, 
# an unremarkable number. Add a hundred of them and you get −920, also unremarkable — floats hold values up to 
# 1.8e308, so −920 is nowhere near any limit.

#What log space is really doing is moving the quantity you care about out of the exponent field and into the 
# mantissa field. The exponent has 11 bits and tops out around ±308 in decimal. 
# The mantissa-plus-exponent together can represent values up to 1e308. By taking logs you store what was the 
# exponent as an ordinary value, and ordinary values have vastly more room than exponents do.

#Why underflow is the more dangerous of the two. Overflow is loud. inf propagates visibly, inf − inf gives nan, 
# and anything downstream looks obviously wrong. Underflow is silent. 0.0 is a perfectly ordinary float. 
# Arithmetic continues, comparisons succeed, nothing raises. Your predict_naive returns 0, which is a valid 
# class label — it just happens to be ham for every long message regardless of content. That's exactly the 
# failure you measured.

# In this project overflow never actually bites: every score is a log-probability, 
# so it's negative, and exp of a negative number can only be small. The risk is entirely at the bottom.


# Why the joint is genuinely that small, P(c, msg) is the probability of generating this exact message from 
# class c. Under the multinomial model there are V^n possible messages of length n, so with V = 8,221 and 
# n = 100 there are around 10^390 of them. Any one specific message is astronomically unlikely. So 1e-400 
# is not a bug or a loss of accuracy. It is the right answer. The model genuinely believes the chance of 
# emitting that precise sequence is about one in 10^400. Float64 simply has no way to write it down.

# words picked by: you - very common and hammy — highest θ in the set, so the longest survival (198)
# call - moderately common, mildly spammy — a mid-range point
# free - the canonical spam word, 10.6× skewed — gives the widest first/both gap (50)
# thursday - rare, nearly neutral, zero count in spam — shortest survival (80) and narrowest gap (5)

# The real message gets ham from both routes. But predict_naive didn't reason its way there; it returned ham 
# because the tie-break takes the lowest class label. It would have returned ham for the spam message too, 
# and did. Past about 90 tokens, predict_naive degrades into the majority-class classifier. It stops reading 
# the message and always answers ham. On this corpus the majority-class classifier scores 86.6%. 
# So if you only ever looked at the headline accuracy, the bug would present as "a bit worse than expected" 
# rather than "broken" — and since only 3 of 1,394 test messages are long enough to trigger it, actual 
# measured accuracy would barely move. That's how something like this survives a test suite and ships.
# -168.221 x 0.434 = -73    ham is 10^73 times more likely
#+149.528 x 0.434 = +65    spam is 10^65 times more likely