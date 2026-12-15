"""Task 3 - sort WhatsApp support tickets, and send unsure ones to a person."""
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]
DATA_PATH = Path(__file__).resolve().parent / "data" / "tickets.csv"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r" +", " ", text)
    return text.strip()


def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.25,
        stratify=df["category"], random_state=42)
    model = build_text_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "macro_f1": round(f1_score(y_test, pred, average="macro"), 3),
    }
    return model, metrics, X_test, y_test


# AI-assisted (Claude), checked by me
def top_words(model, category, n=5):
    """Words / word pairs with the highest log-probability for one category."""
    nb = model.named_steps["nb"]
    words = model.named_steps["tfidf"].get_feature_names_out()
    row = list(nb.classes_).index(category)
    scored = sorted(zip(nb.feature_log_prob_[row], words),
                    key=lambda pair: (-pair[0], pair[1]))
    return [str(word) for _, word in scored[:n]]


def predict_ticket(model, text, min_confidence=0.5):
    probs = model.predict_proba([text])[0]
    best = int(probs.argmax())
    prob = round(float(probs[best]), 2)
    if probs[best] < min_confidence:
        return "needs_human", prob
    return str(model.classes_[best]), prob


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1
    df = pd.read_csv(DATA_PATH)
    model = build_text_model().fit(df["text"], df["category"])
    category, prob = predict_ticket(model, " ".join(argv))
    if category == "needs_human":
        print(f"needs_human ({prob:.2f}) - send to a support agent")
    else:
        print(f"{category} ({prob:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
