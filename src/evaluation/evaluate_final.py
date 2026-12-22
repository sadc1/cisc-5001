import os
import joblib
import numpy as np
import pandas as pd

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
EMBEDDING_DIR = "data/embeddings"
OUTPUT_DIR = "results/classifier_baselines"

os.makedirs(OUTPUT_DIR, exist_ok=True)
def load_split(split):
    X = np.load(f"{EMBEDDING_DIR}/mean/{split}.npy")
    y = np.load(f"{EMBEDDING_DIR}/metadata/{split}_labels.npy")
    return X, y

X_train, y_train = load_split("train")
X_val, y_val = load_split("validation")
X_test, y_test = load_split("test")

# Combine training and validation data
X_train_full = np.concatenate([X_train, X_val])
y_train_full = np.concatenate([y_train, y_val])

print("FINAL DATASET SIZES")
print(f"Training + validation: {len(X_train_full)}")
print(f"Test:                  {len(X_test)}")
print(f"Embedding dimensions:  {X_train_full.shape[1]}")
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=5000,
        random_state=42
    ))
])

print("\nTraining final model...")
model.fit(X_train_full, y_train_full)
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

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
print("FINAL TEST RESULTS")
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
    "pooling": "mean",
    "classifier": "LogisticRegression",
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
    model,
    f"{OUTPUT_DIR}/final_mean_logistic_regression.joblib"
)

# Save individual test predictions
metadata = pd.read_csv(
    f"{EMBEDDING_DIR}/metadata/test.csv"
)

metadata["true_label"] = y_test
metadata["predicted_label"] = predictions
metadata["positive_probability"] = probabilities
metadata["correct"] = predictions == y_test

metadata.to_csv(
    f"{OUTPUT_DIR}/test_predictions.csv",
    index=False
)

print("\nSaved:")
print(f"{OUTPUT_DIR}/final_test_results.csv")
print(f"{OUTPUT_DIR}/final_mean_logistic_regression.joblib")
print(f"{OUTPUT_DIR}/test_predictions.csv")
