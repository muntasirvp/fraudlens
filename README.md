# FraudLens

FraudLens flags risky card payments, shows the evidence behind each score, and drafts a case note for the analyst. A language model may write the note, but code checks every number, citation and recommended action before anyone sees it.

![An alert with its evidence and case note](docs/screenshot.png)

## Results

Measured on the final month of data, which comes after everything used for training. Thresholds are set on a separate validation period to review about 0.5% of payments.

| Model | Average precision | ROC AUC | Precision | Recall |
|---|---|---|---|---|
| Amount only | 0.248 | 0.647 | 46.0% | 23.1% |
| Logistic regression | 0.683 | 0.890 | 88.5% | 54.3% |
| **XGBoost** | **0.771** | **0.902** | **99.7%** | **59.2%** |

About 0.86% of test payments are fraud but only 0.5% get reviewed, so the highest possible recall is 59.4%.

**This data is simulated**, so the precision is far better than a real system would see. As a check on real data, the same model setup on the public ULB dataset (284,807 European card payments) reaches 0.782 average precision and catches 60 of 75 frauds in the last 20% of payments, at 43.8% precision.

Policy retrieval puts the right policy first for 96.5% of 200 sampled alerts, and in the top three for all of them.

## How it works

```
payments -> behaviour features -> XGBoost -> score + SHAP evidence (F1..F6)
                                                    |
                          fraud playbook -> TF-IDF retrieval (P1..P6)
                                                    |
                                       LLM drafts a structured note
                                                    |
                        verifier: numbers, citations, allowed actions
                              | pass                       | fail
                          show note                  template note
```

- **No label leakage.** Fraud is confirmed days after a payment, so terminal fraud rates ignore the latest 7 days, and there are 7-day gaps between training, validation and test.
- **Exact explanations.** Each score is split into feature contributions with TreeSHAP, then written as numbered facts.
- **Grounded notes.** The LLM sees only those facts and the retrieved policies. A note is rejected if it uses a number its cited facts don't contain, cites something that doesn't exist, or recommends an action the policy doesn't allow.
- **Works without an LLM.** With no model configured, or if a call fails, the app writes a template note.

## Run it

A trained model is included.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
uvicorn fraudlens.api:app
```

Open http://localhost:8000 for the analyst page, or http://localhost:8000/docs for the API.

To turn on LLM notes, sign in or set a key, and choose a [Claude model](https://platform.claude.com/docs/en/about-claude/models/overview) that supports structured outputs:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
export FRAUDLENS_LLM_MODEL=<model id>
```

Reproduce the numbers above:

```bash
python -m fraudlens.train            # simulate, train, evaluate
python -m fraudlens.benchmark        # real ULB data, downloads 150 MB
python -m fraudlens.evaluate_notes   # policy retrieval, plus LLM notes if configured
pytest
```

## Limits

- The verifier checks numbers, citations and actions. It cannot tell whether a sentence misreads a fact, so an analyst still decides.
- The ULB features are anonymised, so they can test the classifier but not the explanations.
- The playbook is fictional. The API has no authentication and is meant for local use.

## Credits

The simulator reimplements the design described in [Reproducible Machine Learning for Credit Card Fraud Detection](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook) by Le Borgne et al. The real data is the [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
