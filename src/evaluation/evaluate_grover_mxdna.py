import os
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

import finetune_grover_mxdna as experiment
CHECKPOINT_PATH = (
    "results/finetuned_grover_mxdna/best_model.pt"
)
VALIDATION_PATH = "data/splits/validation.csv"
TEST_PATH = "data/splits/test.csv"
OUTPUT_DIR = "results/finetuned_grover_mxdna/evaluation"
BATCH_SIZE = 16

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = experiment.DEVICE

# Use the tokenizer and settings from the training script.
experiment.tokenizer = experiment.AutoTokenizer.from_pretrained(
    experiment.TOKENIZER_PATH
)

def make_loader(csv_path):
    dataset = experiment.SequenceDataset(csv_path)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=experiment.collate_batch
    )
    return dataset, loader

print("LOADING BEST GROVER + MXDNA MODEL")

model = experiment.GROVERMxDNAClassifier(
    experiment.GROVER_PATH,
    experiment.GROVER_CHECKPOINT,
    experiment.MXDNA_PATH
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.to(DEVICE)
model.eval()

print("\nCheckpoint epoch:", checkpoint["epoch"])
print("Validation AUC:", checkpoint["best_validation_auc"])
print("Saved residual gate:", checkpoint["residual_gate"])
print("Evaluation device:", DEVICE)

def evaluate_with_predictions(model, loader, dataset_name):
    model.eval()
    labels_all = []
    probabilities_all = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            special_tokens_mask = batch[
                "special_tokens_mask"
            ].to(DEVICE)
            labels = batch["labels"]
            logits = model(
                input_ids,
                attention_mask,
                special_tokens_mask
            )
            probabilities = torch.softmax(
                logits,
                dim=1
            )[:, 1]
            labels_all.extend(labels.numpy())
            probabilities_all.extend(
                probabilities.cpu().numpy()
            )
    labels_all = np.asarray(labels_all)
    probabilities_all = np.asarray(probabilities_all)
    predictions = (
        probabilities_all >= 0.5
    ).astype(int)
    metrics = {
        "dataset": dataset_name,
        "n": len(labels_all),
        "accuracy": accuracy_score(
            labels_all, predictions
        ),
        "precision": precision_score(
            labels_all, predictions, zero_division=0
        ),
        "recall": recall_score(
            labels_all, predictions, zero_division=0
        ),
        "f1": f1_score(
            labels_all, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            labels_all, probabilities_all
        )
    }
    predictions_df = pd.DataFrame({
        "true_label": labels_all,
        "predicted_label": predictions,
        "positive_probability": probabilities_all
    })
    return metrics, predictions_df, labels_all, predictions

def print_results(name, metrics, labels, predictions):
    print(name)
    for key, value in metrics.items():
        if key in ("dataset", "n"):
            continue
        print(f"{key:15s}: {value:.6f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(labels, predictions))
    print("\nClassification report:")
    print(
        classification_report(
            labels,
            predictions,
            target_names=["Negative", "Positive"],
            zero_division=0
        )
    )

all_metrics = []
for dataset_name, csv_path in [
    ("validation", VALIDATION_PATH),
    ("test", TEST_PATH)
]:
    dataset, loader = make_loader(csv_path)
    print("\n\nEvaluating:", dataset_name)
    print("Samples:", len(dataset))

    # Full model with learned mixing weight.
    model.residual_gate.data.fill_(
        float(checkpoint["residual_gate"])
    )
    learned_metrics, learned_df, labels, learned_preds = (
        evaluate_with_predictions(
            model,
            loader,
            dataset_name
        )
    )
    print_results(
        f"{dataset_name.upper()} — LEARNED RESIDUAL GATE",
        learned_metrics,
        labels,
        learned_preds
    )
    learned_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{dataset_name}_learned_gate_predictions.csv"
        ),
        index=False
    )
    learned_metrics["condition"] = "learned_gate"
    all_metrics.append(learned_metrics)
    # Same full model but mixing weight is 0.
    model.residual_gate.data.zero_()
    zero_metrics, zero_df, labels, zero_preds = (
        evaluate_with_predictions(
            model,
            loader,
            dataset_name
        )
    )
    print_results(
        f"{dataset_name.upper()} — ZERO RESIDUAL GATE",
        zero_metrics,
        labels,
        zero_preds
    )
    zero_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{dataset_name}_zero_gate_predictions.csv"
        ),
        index=False
    )
    zero_metrics["condition"] = "zero_gate"
    all_metrics.append(zero_metrics)

summary = pd.DataFrame(all_metrics)
summary = summary[
    [
        "dataset",
        "condition",
        "n",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]
]

summary.to_csv(
    os.path.join(OUTPUT_DIR, "gate_ablation_metrics.csv"),
    index=False
)

print("FINAL GATE ABLATION SUMMARY")
print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)
print("\nSaved evaluation results to:")
print(OUTPUT_DIR)
# Restore the learned gate in memory.
model.residual_gate.data.fill_(
    float(checkpoint["residual_gate"])
)
