
import os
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
    confusion_matrix
)
DATA_DIR = "data/splits"
OUTPUT_DIR = "results/kmer_baselines"

os.makedirs(OUTPUT_DIR, exist_ok=True)

K_VALUES = [3, 4, 5]
def load_split(split):
    df = pd.read_csv(f"{DATA_DIR}/{split}.csv")

    return (
        df["sequence"].tolist(),
        df["label"].to_numpy()
    )

X_train_seq, y_train = load_split("train")
X_val_seq, y_val = load_split("validation")
print("DATASET SIZES")
print(f"Training:   {len(X_train_seq)}")
print(f"Validation: {len(X_val_seq)}")

def evaluate(model, X, y):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()
    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }

results = []
for k in K_VALUES:
    print(f"K-MER SIZE: {k}")
    # Build vocabulary from training data only.
    vectorizer = CountVectorizer(
        analyzer="char",
        ngram_range=(k, k),
        lowercase=False,
        binary=False
    )
    X_train = vectorizer.fit_transform(X_train_seq)
    X_val = vectorizer.transform(X_val_seq)
    print(f"Number of features: {X_train.shape[1]}")
    model = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("classifier", LogisticRegression(
            max_iter=5000,
            random_state=42
        ))
    ])

    print("Training Logistic Regression...")

    model.fit(X_train, y_train)

    metrics = evaluate(model, X_val, y_val)

    results.append({
        "k": k,
        "features": X_train.shape[1],
        **metrics
    })

    print("\nValidation results:")

    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

results_df = pd.DataFrame(results)
results_df.to_csv(
    f"{OUTPUT_DIR}/validation_results.csv",
    index=False
)
print("K-MER EXPERIMENTS COMPLETED")
print(
    results_df[
        ["k", "features", "accuracy", "precision",
         "recall", "f1", "roc_auc"]
    ].to_string(index=False)
)

print(f"\nSaved to {OUTPUT_DIR}/validation_results.csv")
