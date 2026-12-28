# Supplier Document Risk Triage with Explainable NLP

A procurement inbox receives payment notices, delivery delay warnings,
penalty clauses, termination letters, quality failures and routine
administration, all mixed together. This project classifies each supplier
document into one of six categories, extracts the money, percentages and
deadlines mentioned, scores its risk with a published rule, and routes it
to a person whenever the model is unsure or the risk is high. Every
prediction can be explained by the words that drove it.

Built by Samiur Rahman, Doctoral Researcher at the University of
Gloucestershire, whose research covers supply chain management, machine
learning, explainable AI, hydrogen freight and Net Zero.

## Demo

The interactive Streamlit app opens with a worked penalty clause already
scored. Pick a different example or paste your own text to see category
probabilities, the words behind the prediction, extracted values, the
risk score with written reasons, and the routing decision. The review
queue tab sorts the test set by risk and lets you move the confidence
threshold to trade coverage against accuracy.

![Demo triage: category probabilities, word contributions and risk score](assets/demo-triage.png)

![Demo queue: highest risk documents and the threshold trade-off](assets/demo-queue.png)

![Demo method: model comparison and evidence charts](assets/demo-method.png)

Changing the worked example rescores the document live:

![Animated demo: switching examples updates category and risk](assets/demo-triage.gif)

### How to run the demo

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py               # regenerates outputs and figures
streamlit run streamlit_app.py
```

Then open the local URL Streamlit prints (usually
http://localhost:8501). The app is deploy-ready for Streamlit Community
Cloud: `streamlit_app.py` sits at the repository root,
`requirements.txt` carries compatible version ranges, and
`.streamlit/config.toml` carries the theme. Tests run with
`python -m unittest discover -s tests`.

## Problem and business relevance

Supplier documents carry money and deadlines. A termination notice read
a week late, or a penalty clause filed as routine administration, costs
far more than the minutes saved by fast filing. The useful system is
therefore not the most accurate classifier in isolation. It is a triage
queue with three properties: confident routine documents move without
touching a person, uncertain documents go to a reviewer, and high-risk
documents always go to a person however confident the model feels. This
project builds and measures exactly that combination.

## Data

Synthetic data by design, generated in `src/data.py` with seed 42. No
real supplier, contract or person is represented. The assumptions are
stated so the method, not the specific numbers, is what transfers.

- 2,400 documents, balanced across six categories: payment terms,
  delivery delay, penalty and liability, termination, quality and
  compliance, and routine administration.
- Each category is written from eight distinct wording families, 48 in
  total, with shared operational sentences and boilerplate.
- About 20% of documents carry a distractor sentence from a different
  category, as real mixed-purpose emails do.
- Amounts, percentages, day counts and purchase order references are
  inserted as slots, so extraction can be checked exactly.

## Approach

1. **Classification.** Word TF-IDF over one and two word phrases feeds
   logistic regression. Linear weights keep every prediction explainable
   as a sum of word contributions.
2. **Comparison models.** A majority baseline and a word plus character
   n-gram model are trained on identical splits.
3. **Two evaluations.** A random stratified split (1,800 train, 600
   test), and a held-out wording split where two whole wording families
   per category never appear in training. The second split imitates a
   new supplier writing in a new way.
4. **Extraction.** Money, percentages, day counts, references and urgent
   wording are extracted by checked rules in `src/extract.py`, kept
   separate from the model so a reviewer can verify each value.
5. **Risk score.** A published 0 to 100 rule in `src/risk.py` combines
   category probabilities with extracted amounts, percentages, deadlines
   and urgent wording. Every point is returned with a written reason.
6. **Routing.** A document auto-routes only when confidence is at least
   0.70 and the risk score is below 65. Everything else goes to a human.

## Findings

All numbers below come from running `python main.py` on seed 42 and are
stored in `outputs/metrics.json`.

| Model | Random split accuracy | Held-out wording accuracy |
| --- | ---: | ---: |
| Majority baseline | 16.7% | 15.5% |
| Word TF-IDF logistic regression | 95.8% | 63.1% |
| Word plus character TF-IDF logistic regression | 95.7% | 70.2% |

- The headline 95.8% flatters the model. On wording families never seen
  in training, the explainable word model falls to 63.1%. Any honest
  deployment plan starts from the second number.
- Character n-grams generalise better to new wording (70.2% against
  63.1%) at almost no cost on the random split, but their features are
  harder to explain to a reviewer. That trade-off is the central design
  decision, and the demo keeps the word model so explanations stay clean.
- Distractor sentences hurt: accuracy is 82.5% on test documents with a
  sentence from another category, against 100% without one.
- Per-category F1 on the random split ranges from 0.924 for routine
  administration to 0.976 for delivery delay. Routine administration is
  hardest because its wording overlaps everything else.
- Confidence is roughly honest. The expected calibration error is 0.048,
  and the model is slightly under-confident in the middle bins: documents
  scored 70 to 85% confident were 97.8% correct.
- Under the routing rule (confidence at least 0.70 and risk below 65),
  81.5% of test documents auto-route at 99.8% accuracy, and all 59
  high-risk documents go to a person.
- Workload illustration, under stated assumptions only: at 1,200
  documents a month and 6 manual minutes each, all-manual triage takes
  120 hours. The routing rule leaves 222 documents for people, about
  22.2 hours. These are arithmetic consequences of the assumptions and
  the synthetic test set, not a promised saving.

![Confusion matrix on the random split test set](figures/01_confusion_matrix.png)

![Triage trade-off between coverage and accuracy](figures/03_triage_tradeoff.png)

![Strongest word features per category](figures/05_top_terms.png)

## Repository layout

```text
main.py               trains models, writes outputs and figures
streamlit_app.py      interactive demo
src/data.py           synthetic corpus generator
src/extract.py        rule-based value extraction
src/model.py          models, evaluation, explanations
src/risk.py           transparent risk scoring rule
tests/test_core.py    unit and smoke tests
outputs/              metrics, predictions, corpus (generated)
figures/              charts (generated)
assets/               demo screenshots and animation
STUDY-GUIDE.md        plain-words guide to explaining this project
```

## Limitations

- Synthetic wording is cleaner and more separable than a real inbox.
  Real documents mix topics, quote earlier threads and use supplier
  specific jargon. Expect lower accuracy and plan the human queue from
  the held-out wording result, not the random split.
- The corpus is balanced by construction. A real inbox is mostly routine,
  so precision on rare high-risk categories needs re-measuring on real
  class frequencies before deployment.
- The risk score is a triage rule with hand-set points, not a legal or
  financial assessment. It ranks a queue; it does not interpret a clause.
- Extraction rules cover pounds, percentages, day counts and one
  reference format. Other currencies, written-out numbers and dates in
  words would need more rules and tests.
- The model has no memory of supplier history. A first delay from a
  reliable carrier and a tenth delay from a failing one score the same
  if the words match.

## Licence

MIT. Author: Samiur Rahman.
