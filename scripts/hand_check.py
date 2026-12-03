"""Compare a paper calculation against the model for one short test message."""

import math

from spam_filter.counts import fit_counts
from spam_filter.data import load_sms_spam
from spam_filter.model import MultinomialNaiveBayes
from spam_filter.split import train_test

texts, labels = load_sms_spam()
X_train, X_test, y_train, y_test = train_test(texts, labels)
model = MultinomialNaiveBayes(fit_counts(X_train, y_train), alpha=1.0)

msg = "No b4 Thursday"
s = model.log_scores(msg)
print(f"margin {s[1] - s[0]:+.6f}   predict {model.predict(msg)}   "
      f"P(spam) {math.exp(model.predict_log_proba(msg)[1]):.3e}")




#Step 4 — the README section

#Keep it as a running total, not a wall of fractions — the accumulation is the thing you want the reader to follow:

#Worked example: "No b4 Thursday"

#Tokenises to ["no", "b4", "thursday"]. With V = 8,221 and α = 1, the smoothed denominators are 59,167 for ham and 21,391 for spam.

#Classification starts at the log prior odds, ln(560/3620) = −1.866, and each word adds ln[P(w|spam)/P(w|ham)]:

#	counts (ham, spam)	term	running total
#prior	3620, 560	—	−1.866
#no	192, 40	−0.532	−2.398
#b4	7, 4	+0.547	−1.851
#thursday	4, 0	−0.592	−2.443

#The total stays below zero, so the message is classified ham — correctly.

#Two details are worth pausing on. b4 argues for spam: texting shorthand is 1.73 times more frequent in spam here, and it pulls the running total back above where the prior started. And thursday never appears in training spam, so its spam probability is the pure smoothing floor 1/21,391. Without smoothing that term would be ln(0) = −∞, and this message — along with any other containing a ham-only word — would be classified ham with certainty regardless of what else it said.

#model.log_scores("No b4 Thursday") returns a margin of −2.442671, matching the hand calculation.