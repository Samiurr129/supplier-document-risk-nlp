# Study Guide: Supplier Document Risk Triage

## Shortest summary to memorise

Six supplier document types. Word TF-IDF plus logistic regression sorts
them, rules extract money and deadlines, a published rule scores risk,
and anything unsure or high risk goes to a person. Random split accuracy
95.8%, but only 63.1% on wording never seen in training. That gap is the
project. Character n-grams close part of it, reaching 70.2%, but explain
less cleanly.

## The problem in plain words

A procurement inbox mixes routine notes with termination letters and
penalty clauses. Fast filing is worth little if a costly document is
filed wrong. So the system has three jobs: move confident routine
documents automatically, send uncertain ones to a reviewer, and always
send high-risk ones to a person. Accuracy alone does not describe that
system. Coverage, accuracy on the auto-routed share, and the high-risk
override do.

## Concepts step by step

### 1. Turning text into numbers with TF-IDF

A model cannot read words. TF-IDF gives each word or two-word phrase a
number for each document.

- Term frequency: how often the term appears in this document.
- Inverse document frequency: terms appearing in almost every document,
  like "please" and "agreement", carry little signal and are down-weighted.
- Rare, category-specific terms, like "liquidated damages" or
  "remittance", keep high weight.

Shortest syntax:

```python
TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
```

`ngram_range=(1, 2)` means single words and two-word phrases.
`sublinear_tf=True` replaces a count with its logarithm, so the tenth
mention of "payment" adds far less than the first. `min_df=2` drops
terms seen in only one document.

### 2. Logistic regression as a word-weight scoreboard

For each category the model learns one weight per term. A document score
for a category is the sum over its terms of TF-IDF value times weight,
plus an intercept. The six scores pass through the softmax function to
become probabilities that sum to one.

Maths by hand: suppose "damages" has weight 2.1 for penalty and its
TF-IDF value in a document is 0.4. Its contribution is 2.1 x 0.4 = 0.84
added to the penalty score. The demo explanation chart is exactly these
products, largest first. There is no hidden step to apologise for.

### 3. Why two evaluations

A random split lets the same wording families appear in train and test,
so the model can memorise phrasing. Real deployment meets new suppliers
writing in new ways. The held-out wording split removes two whole wording
families per category from training. Accuracy falls from 95.8% to 63.1%
for the word model. That fall measures memorisation, and it is the
number to plan with.

### 4. Character n-grams

Instead of whole words, character n-grams use short letter sequences,
here three to five characters inside word boundaries. "Termination",
"terminate" and "terminating" share most of their pieces, so the model
copies less exact phrasing and generalises better: 70.2% on held-out
wording. The cost is explanation. A reviewer understands the weight on
"liquidated damages" at a glance. The weight on "liq" needs work.

### 5. Extraction by rules, not by the model

Money, percentages, day counts and references follow patterns, so
regular expressions extract them exactly and a reviewer can check each
value against the text. Shortest syntax:

```python
re.findall(r"£\s?([\d,]+(?:\.\d{1,2})?)", text)
```

Keeping extraction separate also means a classification error does not
corrupt the extracted deadline, and an extraction error does not move
the category.

### 6. The risk rule

Base points come from category probabilities: penalty and liability 55,
termination 50, quality and compliance 42, delivery delay 30, payment
terms 18, routine administration 4, each weighted by its probability.
Extracted values add points: a large amount up to 18, a large percentage
up to 12, a short deadline up to 10, urgent wording up to 15. The score
is capped at 100 and every addition returns a written reason. It ranks a
queue. It is not legal advice.

### 7. Confidence, calibration and the threshold

Confidence is the largest category probability. Calibration asks whether
80% confident documents are right about 80% of the time. Here the
expected calibration error is 0.048 and the model is slightly
under-confident in the middle: the 70 to 85% bin was 97.8% correct.

The routing threshold trades coverage against accuracy. At 0.70 with the
high-risk override, 81.5% auto-route at 99.8% accuracy on the synthetic
test set. Raising the threshold sends more work to people for a smaller
error rate. That is a management decision about reviewer time, not a
property of the model.

### 8. Distractor sentences

About 20% of synthetic documents contain a sentence from another
category. Accuracy on those is 82.5%, against 100% without. Mixed-purpose
real emails will behave like the distractor slice, which is why the
human queue exists.

## Interview questions with model answers

**Why logistic regression and not a larger language model?**
The queue needs explanations a reviewer can dispute, probabilities that
behave, and cheap retraining when wording drifts. A linear model gives
word-level contributions directly. The held-out wording test also shows
the bottleneck is new phrasing, which more capacity alone does not fix.

**Your accuracy is 95.8%. Would you deploy it?**
Not on that number. It comes from a random split where wording families
repeat. On unseen wording the same model scores 63.1%. I would deploy
only with the confidence threshold and high-risk override, measure on
real class frequencies, and retrain on reviewed documents.

**Why did character n-grams generalise better?**
They share letter pieces across word forms, so "terminate" in training
helps with "termination" in test. Whole-word features treat those as
unrelated. The trade-off is weaker explanations.

**How is the risk score different from the classifier?**
The classifier estimates what the document is. The risk rule combines
that with how much money, what percentage and how short a deadline the
document mentions. A confident routine note about a large sum can still
score above a vague penalty clause, and every point has a reason.

**What breaks first on real data?**
Class imbalance and quoted email threads. The synthetic corpus is
balanced; a real inbox is mostly routine, so precision on rare
categories must be re-measured. Quoted history also mixes categories in
one document, like the distractor slice where accuracy fell to 82.5%.

**How would you improve it next?**
Collect reviewer corrections as training data, add supplier history
features, test a character model with word-level explanation summaries,
and monitor accuracy by wording drift each month.

## Practise checklist

- [ ] Explain TF-IDF in one sentence, with the "please" example.
- [ ] Compute a word contribution by hand: weight times TF-IDF value.
- [ ] Say both accuracies, 95.8% and 63.1%, and why they differ.
- [ ] Explain why character n-grams reached 70.2% on unseen wording.
- [ ] Walk through the risk points for the penalty example in the demo.
- [ ] State the routing rule and why high risk overrides confidence.
- [ ] Give the distractor result, 82.5% against 100%, unprompted.
- [ ] Name three limitations without looking at the README.
- [ ] Run `python main.py` and the tests from a clean checkout.
- [ ] Change the threshold in the demo and describe the trade-off aloud.
