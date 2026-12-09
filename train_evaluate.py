import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)

from text_utils import clean_text

df = pd.read_csv("data/tickets.csv")
df["clean"] = df["text"].apply(clean_text)

X = df["clean"]
y = df["label"]

X_train, X_test, y_train, y_test, text_train, text_test = train_test_split(
    X, y, df["text"], test_size=0.2, stratify=y, random_state=42
)
print(f"Train size: {len(X_train)}   Test size: {len(X_test)}\n")

models = {
    "Naive Bayes (baseline)": make_pipeline(TfidfVectorizer(), MultinomialNB()),
    "Logistic Regression":    make_pipeline(TfidfVectorizer(), LogisticRegression(C=10, max_iter=1000)),
}

labels = sorted(y.unique())
results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="macro")
    results[name] = (acc, f1, pred)

    print("=" * 60)
    print(name)
    print(f"Accuracy : {acc:.4f}")
    print(f"Macro F1 : {f1:.4f}")
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(labels)
    print(confusion_matrix(y_test, pred, labels=labels))
    print("\nClassification report:")
    print(classification_report(y_test, pred))

    ConfusionMatrixDisplay.from_predictions(y_test, pred, labels=labels, xticks_rotation=30, cmap="Blues")
    plt.title(name)
    plt.tight_layout()
    plt.savefig("confusion_" + name.split()[0].lower() + ".png")
    plt.close()

print("=" * 60)
print("MODEL COMPARISON")
comparison = pd.DataFrame(
    {name: {"Accuracy": r[0], "Macro F1": r[1]} for name, r in results.items()}
).T
print(comparison.round(4))

best_name = max(results, key=lambda n: results[n][1])
best_model = models[best_name]
best_pred = results[best_name][2]
print(f"\nBest model: {best_name}")

for name, (acc, f1, pred) in results.items():
    wrong = pd.DataFrame({"text": text_test.values, "true": y_test.values, "predicted": pred})
    wrong = wrong[wrong["true"] != wrong["predicted"]]
    print(f"\nIncorrect predictions of {name} ({len(wrong)}):")
    print(wrong.to_string(index=False))

probs = best_model.predict_proba(X_test)
confidence = probs.max(axis=1)
correct = (best_pred == y_test.values)

print("\nTHRESHOLD STUDY (best model, test set)")
print("threshold | sent to manual review | accuracy on the rest")
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    kept = confidence >= t
    review_pct = 100 * (1 - kept.mean())
    acc_kept = correct[kept].mean() if kept.sum() > 0 else float("nan")
    print(f"   {t:.1f}    |        {review_pct:5.1f}%         |       {acc_kept:.3f}")

joblib.dump(best_model, "model.pkl")
print("\nSaved best model to model.pkl")