# saves the baseline's mistakes on the test set + a confusion matrix image
from pathlib import Path

import joblib
import matplotlib
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Negative", "Neutral", "Positive"]

test = pd.read_csv(ROOT / "data" / "test.csv")
model = joblib.load(ROOT / "models" / "baseline.joblib")
test["pred"] = model.predict(test.text)
test["conf"] = model.predict_proba(test.text).max(axis=1).round(2)

out = ROOT / "reports"
out.mkdir(exist_ok=True)
wrong = test[test.pred != test.sentiment].sort_values("conf", ascending=False)
wrong[["text", "sentiment", "pred", "conf"]].to_csv(out / "baseline_errors.csv", index=False)
print(len(wrong), "wrong out of", len(test))

fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay.from_predictions(test.sentiment, test.pred, labels=LABELS, cmap="Blues", ax=ax, colorbar=False)
ax.set_title("TF-IDF baseline - test set")
plt.tight_layout()
plt.savefig(out / "confusion_baseline.png", dpi=130)
