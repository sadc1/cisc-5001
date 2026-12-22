import os
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

EMBEDDING_DIR = "data/embeddings"
OUTPUT_DIR = "results/classifier_baselines"

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
def load_split(split, pooling):
    X = np.load(f"{EMBEDDING_DIR}/{pooling}/{split}.npy")
    y = np.load(f"{EMBEDDING_DIR}/metadata/{split}_labels.npy")
    if len(X) != len(y):
        raise ValueError(f"{split}: embedding and label counts do not match")
    return X, y

def get_models():
    return {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=5000,
                random_state=RANDOM_STATE
            ))
        ]),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

def evaluate_model(model, X, y):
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
for pooling in ["cls", "mean"]:
    print(f"POOLING METHOD: {pooling.upper()}")
    X_train, y_train = load_split("train", pooling)
    X_val, y_val = load_split("validation", pooling)
    print(f"Training samples:   {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Embedding dimension: {X_train.shape[1]}")
    for model_name, model in get_models().items():
        print(f"\nTraining: {model_name}")
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_val, y_val)
        result = {
            "pooling": pooling,
            "classifier": model_name,
            **metrics
        }
        results.append(result)
        print("\nValidation results:")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}" if isinstance(value, float)
                  else f"{metric}: {value}")
        print("\nClassification report:")
        print(classification_report(
            y_val,
            model.predict(X_val),
            target_names=["TRF-unannotated", "Tandem repeat"],
            zero_division=0
        ))
results_df = pd.DataFrame(results)
results_df.to_csv(
    f"{OUTPUT_DIR}/validation_results.csv",
    index=False
)
print("ALL BASELINE EXPERIMENTS COMPLETED")
print("\nValidation comparison:")
print(
    results_df[
        ["pooling", "classifier", "accuracy", "precision",
         "recall", "f1", "roc_auc"]
    ].to_string(index=False)
)
print(f"\nResults saved to: {OUTPUT_DIR}/validation_results.csv")
