import math

import pytest

from spam_filter.counts import fit_counts


def test_counts_occurrences_not_presence():
    c = fit_counts(["free free free"], [1])
    assert c.word_counts[1]["free"] == 3        # multinomial, not Bernoulli


def test_vocabulary_is_sorted_union_across_classes():
    c = fit_counts(["ham word", "spam word"], [0, 1])
    assert c.vocabulary == ("ham", "spam", "word")


def test_totals_reconcile():
    c = fit_counts(["a b", "b c c"], [0, 1])
    assert c.doc_counts == {0: 1, 1: 2 - 1}
    assert c.total_tokens[0] == 2
    assert c.total_tokens[1] == 3
    assert sum(c.total_tokens.values()) == 5


def test_unseen_word_absent_from_vocabulary():
    c = fit_counts(["win cash now"], [1])
    assert "lottery" not in c.vocabulary


def test_priors_sum_to_one():
    c = fit_counts(["a", "b", "c d"], [0, 1, 1])
    assert sum(c.priors.values()) == pytest.approx(1.0)


def test_priors_are_document_frequencies():
    c = fit_counts(["a", "b", "c d"], [0, 1, 1])
    assert c.priors == {0: pytest.approx(1 / 3), 1: pytest.approx(2 / 3)}


def test_log_priors_are_logs_of_priors():
    c = fit_counts(["a", "b", "c d"], [0, 1, 1])
    for k, p in c.priors.items():
        assert c.log_priors[k] == pytest.approx(math.log(p))


def test_absent_class_has_no_prior_rather_than_zero():
    c = fit_counts(["only ham here"], [0])
    assert set(c.priors) == {0}



#SPLIT  seed=42  test_size=0.25
#  train 4,180 messages, test 1,394

#PRIORS (training split only)
#  P( ham) = 3,620 / 4,180 = 0.866029   log = -0.143837
#  P(spam) =   560 / 4,180 = 0.133971   log = -2.010130

#  log prior odds (spam vs ham) = -1.866293

#VOCABULARY
#  V (train only)  = 8,221
#  V (full corpus) = 9,661   <- must be strictly larger

#TOKEN TOTALS AND LAPLACE DENOMINATORS (alpha = 1)
#   ham: N_c =  50,946   N_c + aV =  59,167
#  spam: N_c =  13,170   N_c + aV =  21,391

#MOST FREQUENT TOKENS
#   ham: i, you, to, the, a, u, and, in
#  spam: to, a, call, you, your, free, the, for



# predictions start at ln(0.133971 / 0.866029) = ln(0.1547), which = -1.866293. each word adds it's own likelihood 
# ratio, positive if the word is more common in spam and negative if the word is more common in ham. Crossing zero on the nats scale classifies 
# the email as spam. The training split holds 6.46 ham messages for every spam message, classification starts at 1.87 nats in favour of hame
# and must go past 0 on the nats scale to be classified as spam. 6.46 is obtained through the ratio of ham to spam from the training dataset.
# Because the prior odds are 6.46:1 against spam, a single word 6.46 times more common in spam is exactly enough to neutralise,
# the prior and the evidence needed to undo it are the same quantity read from opposite ends.