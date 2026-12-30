# tf-idf + logistic regression baseline
# char n-grams help a lot with hinglish because the same word gets spelled 5 ways (nahi, nhi, nai, nahin)
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "models"
LABELS = ["Negative", "Neutral", "Positive"]


def build(C=2.0):
    feats = FeatureUnion([
        ("word", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])
    return make_pipeline(feats, LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))


def main():
    train = pd.read_csv(DATA / "train.csv")
    val = pd.read_csv(DATA / "val.csv")
    test = pd.read_csv(DATA / "test.csv")

    best = None
    for C in [0.5, 1, 2, 4, 8]:
        m = build(C).fit(train.text, train.sentiment)
        f1 = f1_score(val.sentiment, m.predict(val.text), average="macro")
        print(f"C={C}: val macro F1 {f1:.3f}")
        if best is None or f1 > best[1]:
            best = (C, f1)

    C = best[0]
    model = build(C).fit(pd.concat([train.text, val.text]), pd.concat([train.sentiment, val.sentiment]))
    pred = model.predict(test.text)
    f1 = f1_score(test.sentiment, pred, average="macro")
    print(f"\nbest C={C}, test macro F1 = {f1:.3f}\n")
    print(classification_report(test.sentiment, pred, labels=LABELS, digits=3))
    print(pd.DataFrame(confusion_matrix(test.sentiment, pred, labels=LABELS), index=LABELS, columns=LABELS))

    OUT.mkdir(exist_ok=True)
    joblib.dump(model, OUT / "baseline.joblib")
    res = {"model": "tfidf_logreg", "C": C, "test_macro_f1": round(f1, 4),
           "test_accuracy": round(float((pred == test.sentiment).mean()), 4)}
    (OUT / "baseline_results.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
