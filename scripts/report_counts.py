import math

from spam_filter.counts import fit_counts
from spam_filter.data import load_sms_spam
from spam_filter.model import MultinomialNaiveBayes
from spam_filter.split import SEED, TEST_SIZE, train_test
from spam_filter.tokenise import tokenise

texts, labels = load_sms_spam()
X_train, X_test, y_train, y_test = train_test(texts, labels)
counts = fit_counts(X_train, y_train)

names = {0: "ham", 1: "spam"}

print(f"SPLIT  seed={SEED}  test_size={TEST_SIZE}")
print(f"  train {len(X_train):,} messages, test {len(X_test):,}")

print("\nPRIORS (training split only)")
for c in sorted(counts.doc_counts):
    k, p, lp = counts.doc_counts[c], counts.priors[c], counts.log_priors[c]
    print(f"  P({names[c]:>4}) = {k:>5,} / {counts.n_docs:,} = {p:.6f}   log = {lp:+.6f}")

spam_odds = counts.log_priors[1] - counts.log_priors[0]
print(f"\n  log prior odds (spam vs ham) = {spam_odds:+.6f}")

print("\nVOCABULARY")
print(f"  V (train only)  = {counts.V:,}")
full_V = len({w for t in texts for w in tokenise(t)})
print(f"  V (full corpus) = {full_V:,}   <- must be strictly larger")

print("\nTOKEN TOTALS AND LAPLACE DENOMINATORS (alpha = 1)")
for c, n in sorted(counts.total_tokens.items()):
    print(f"  {names[c]:>4}: N_c = {n:>7,}   N_c + aV = {n + counts.V:>7,}")

print("\nMOST FREQUENT TOKENS")
for c in sorted(counts.word_counts):
    top = ", ".join(w for w, _ in counts.word_counts[c].most_common(8))
    print(f"  {names[c]:>4}: {top}")

model = MultinomialNaiveBayes(counts, alpha=1.0)
print("\nSMOOTHING FLOOR (alpha = 1)")
for c in model.classes:
    floor = math.log(model.alpha) - model._log_denominator[c]
    print(f"  {names[c]:>4}: log P(unseen-in-class) = {floor:+.6f}")





#SPLIT  seed=42  test_size=0.25
#  train 4,180 messages, test 1,394

#PRIORS (training split only)
#  P( ham) = 3,620 / 4,180 = 0.8660
#  P(spam) =   560 / 4,180 = 0.1340

#VOCABULARY
#  V (train only)  = 8,221
#  V (full corpus) = 9,661   <- must be strictly larger

#TOKEN TOTALS AND LAPLACE DENOMINATORS (alpha = 1)
#   ham: N_c =  50,946   N_c + aV =  59,167
#  spam: N_c =  13,170   N_c + aV =  21,391

#MOST FREQUENT TOKENS
#   ham: i, you, to, the, a, u, and, in
#  spam: to, a, call, you, your, free, the, for

#SMOOTHING FLOOR (alpha = 1)
#   ham: log P(unseen-in-class) = -10.988119
#  spam: log P(unseen-in-class) = -9.970726


# no leakage into test set since training set vocabulary < full corpus vocabulary. Stratified sampling held
# across P(ham) and P (spam). Frequent tokens in spam are unique, whereas frequent tokens in ham are stopwords. 
# Ratio of smoothing term to the real term: 8221 / 50946 appx. 16%, whereas 8221 / 13170 appx. 62%. Spam has a 
# quarter of ham's tokens however has the same aV added to it so the smoothing floor for ham sits much higher than spam.
# MLE fails because for the case where a word was not spotted once in the 560 spam training data, it assigns a prob
# of 0 for spam despite the other words that may be accompanying it and thus classifies it as ham. MLE would assert that 
# an unobserved event is impossible. Smoothing carried out to avoid an "impossible likelihood". By adding aV to each outcome, i.e. 
# spam and ham, an unseen word "sofa" for example is not an impossible outcome for spam. From the figures used here,
# adding aV to spam and ham counts must be done to the denominators or probabilities would exceed 1.
# adding 8221 values to the spam training set which contained 13170 is a large injection and so carries alot of weight
# in prediction which is why unfamiliar words kept leaning toward spam. Too much injection results in 
# every word looking equally likely as spam, too little injection and the model assumes that because it wasn't
# present in training, then it's absense must mean it is impossible for a particular class. +1.017 difference between the 
# smoothing values suggests a structural bias towards spam. A negative difference would point to a structural bias
# towards ham.