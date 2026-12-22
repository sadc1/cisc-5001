
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
OUTPUT_DIR = "results/kmer_baselines"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SELECTED_K = 3

def load_split(split):
    df = pd.read_csv(f"data/splits/{split}.csv")
    return df["sequence"].tolist(), df["label"].to_numpy()

X_train, y_train = load_split("train")
X_val, y_val = load_split("validation")
X_test, y_test = load_split("test")
# Combine training and validation data
X_train_full = X_train + X_val
y_train_full = np.concatenate([y_train, y_val])

print("FINAL DATASET SIZES")
print(f"Training + validation: {len(X_train_full)}")
print(f"Test: {len(X_test)}")
vectorizer = CountVectorizer(
    analyzer="char",
    ngram_range=(SELECTED_K, SELECTED_K),
    lowercase=False,
    binary=False
)
X_train_features = vectorizer.fit_transform(X_train_full)
X_test_features = vectorizer.transform(X_test)
print(f"\nSelected k: {SELECTED_K}")
print(f"Number of features: {X_train_features.shape[1]}")
model = Pipeline([
    ("scaler", StandardScaler(with_mean=False)),
    ("classifier", LogisticRegression(
        max_iter=5000,
        random_state=42
    ))
])
print("\nTraining final 3-mer model")
model.fit(X_train_features, y_train_full)
predictions = model.predict(X_test_features)
probabilities = model.predict_proba(X_test_features)[:, 1]

metrics = {
    "accuracy": accuracy_score(y_test, predictions),
    "precision": precision_score(y_test, predictions, zero_division=0),
    "recall": recall_score(y_test, predictions, zero_division=0),
    "f1": f1_score(y_test, predictions, zero_division=0),
    "roc_auc": roc_auc_score(y_test, probabilities)
}

tn, fp, fn, tp = confusion_matrix(
    y_test, predictions, labels=[0, 1]
).ravel()
print("FINAL 3-MER TEST RESULTS")
for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

print("\nConfusion matrix:")
print(f"TN: {tn}")
print(f"FP: {fp}")
print(f"FN: {fn}")
print(f"TP: {tp}")

print("\nClassification report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["TRF-unannotated", "Tandem repeat"],
    zero_division=0
))
pd.DataFrame([{
    "k": SELECTED_K,
    **metrics,
    "tn": tn,
    "fp": fp,
    "fn": fn,
    "tp": tp
}]).to_csv(
    f"{OUTPUT_DIR}/final_test_results.csv",
    index=False
)
joblib.dump(
    {"vectorizer": vectorizer, "model": model},
    f"{OUTPUT_DIR}/final_3mer_logistic_regression.joblib"
)
print("\nSaved final test results and model.")
