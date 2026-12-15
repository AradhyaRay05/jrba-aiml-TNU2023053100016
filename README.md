# JRBA Section 2 – AI / ML Developer

This repository contains my practical work for the AI / ML Developer assessment. The project uses Malligai Fibernet's sample customer and support-ticket data to explore churn, compare simple classification models, and route support messages to the right category.

## What is included

| File or folder | Purpose |
|---|---|
| `data/customers.csv` | Customer records used for cleaning, EDA and churn modelling |
| `data/tickets.csv` | Labeled support messages used for text classification |
| `prep.py` | Cleans customer data and creates the EDA chart |
| `train.py` | Trains and evaluates the churn models, including a leakage demonstration and group check |
| `tickets.py` | Trains a TF-IDF ticket classifier and sends low-confidence predictions for human review |
| `ml_utils.py` | Helper functions covered by the debugging tests |
| `tests/test_ml.py` | Automated tests for cleaning, modelling, ticket classification and helper functions |
| `MODEL_CARD.md` | Model purpose, evaluation, fairness observations and safe-use limits |
| `BUGS.md` | Summary of the helper-code bugs and their fixes |
| `.github/workflows/tests.yml` | Runs pytest on pushes and pull requests |

## Requirements

- Python 3.10 or newer
- pandas
- scikit-learn
- matplotlib
- pytest

## Setup

Clone the repository and move into the project directory:

```bash
git clone https://github.com/AradhyaRay05/jrba-aiml-TNU2023053100016.git
cd jrba-aiml-TNU2023053100016
```

Create and activate a virtual environment.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the tasks

Run each command from the repository's top-level directory.

| Command | What it does | Output |
|---|---|---|
| `python prep.py` | Reads and cleans the customer data, prints the row and churn summary, and creates the EDA chart | `out/customers_clean.csv`, `out/eda.png` |
| `python train.py` | Compares the baseline, logistic regression, balanced logistic regression and decision tree; also prints cross-validation and group metrics | `out/metrics.json` |
| `python tickets.py "Net not working since morning"` | Predicts a support-ticket category; low-confidence messages are marked `needs_human` | Prediction in the terminal |

You can also pass a different customer CSV path to the preparation script:

```bash
python prep.py path/to/customers.csv
```

The ticket command expects a message inside quotation marks. For example:

```bash
python tickets.py "Bill paid but internet is still not active"
```

## Run the tests

```bash
python -m pytest -v
```

The GitHub Actions workflow runs the same test command for pushes and pull requests.

## Notes on model use

The churn model is a small assessment prototype, not a production decision system. Its predictions should only support a human-reviewed retention conversation. They must not be used to disconnect customers, deny service, set prices, or make decisions based on a customer's location. The post-disconnection field `final_bill_raised` is excluded from the actual model because it would leak information that is not available at prediction time.

The ticket classifier is trained on a small labeled sample. Messages it cannot classify confidently should be reviewed by a support agent, especially short, ambiguous or Tamil-script messages.

## Assessment materials

The written report, AI usage log and short demo video are maintained separately in the Google Drive submission folder, as required by the assessment instructions.

---

This is an educational assessment project using the supplied fictional Malligai Fibernet dataset.
