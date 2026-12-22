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
    confusion_matrix
)

import finetune_grover_mxdna as experiment


CHECKPOINT_PATH = (
    "results/frozen_grover_mxdna/best_model.pt"
)

OUTPUT_DIR = "results/frozen_grover_mxdna/evaluation"

DATASETS = {
    "validation": "data/splits/validation.csv",
    "test": "data/splits/test.csv"
}

BATCH_SIZE = 16
DEVICE = experiment.DEVICE

os.makedirs(OUTPUT_DIR, exist_ok=True)

experiment.tokenizer = experiment.AutoTokenizer.from_pretrained(
    experiment.TOKENIZER_PATH
)

print("LOADING FROZEN GROVER + MXDNA CHECKPOINT")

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

learned_gate = float(checkpoint["residual_gate"])

print("Best epoch:", checkpoint["epoch"])
print("Validation AUC:", checkpoint["best_validation_auc"])
print("Learned residual gate:", learned_gate)

def evaluate(loader):

    model.eval()

    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for batch in loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            special_tokens_mask = batch[
                "special_tokens_mask"
            ].to(DEVICE)

            logits = model(
                input_ids,
                attention_mask,
                special_tokens_mask
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )[:, 1]

            all_labels.extend(
                batch["labels"].numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    labels = np.asarray(all_labels)
    probabilities = np.asarray(all_probabilities)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "f1": f1_score(
            labels, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(labels, probabilities)
    }

    return labels, probabilities, predictions, metrics

summary = []
for dataset_name, csv_path in DATASETS.items():
    print("DATASET:", dataset_name.upper())
    source_df = pd.read_csv(csv_path)

    dataset = experiment.SequenceDataset(csv_path)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=experiment.collate_batch
    )

    print("Samples:", len(dataset))

    results = {}

    model.residual_gate.data.fill_(learned_gate)

    labels, probabilities, predictions, metrics = evaluate(
        loader
    )

    results["learned_gate"] = (
        labels, probabilities, predictions, metrics
    )

    print("\nLEARNED MXDNA GATE")
    for name, value in metrics.items():
        print(f"{name:12s}: {value:.6f}")

    print("Confusion matrix:")
    print(confusion_matrix(labels, predictions))

    model.residual_gate.data.zero_()

    labels, probabilities, predictions, metrics = evaluate(
        loader
    )

    results["zero_gate"] = (
        labels, probabilities, predictions, metrics
    )

    print("\nZERO MXDNA GATE — FROZEN GROVER ONLY")
    for name, value in metrics.items():
        print(f"{name:12s}: {value:.6f}")

    print("Confusion matrix:")
    print(confusion_matrix(labels, predictions))

    learned = results["learned_gate"]
    zero = results["zero_gate"]

    output_df = source_df.copy()

    output_df["learned_gate_probability"] = learned[1]
    output_df["learned_gate_prediction"] = learned[2]

    output_df["zero_gate_probability"] = zero[1]
    output_df["zero_gate_prediction"] = zero[2]

    output_df["probability_difference"] = (
        learned[1] - zero[1]
    )

    output_df["absolute_probability_difference"] = (
        np.abs(learned[1] - zero[1])
    )

    output_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{dataset_name}_predictions.csv"
        ),
        index=False
    )

    for condition, result in results.items():

        row = {
            "dataset": dataset_name,
            "condition": condition,
            "n": len(labels)
        }

        row.update(result[3])
        summary.append(row)

summary_df = pd.DataFrame(summary)
summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "gate_ablation_metrics.csv"
    ),
    index=False
)

print("FROZEN GROVER + MXDNA: FINAL COMPARISON")
print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)
print("\nSaved results to:", OUTPUT_DIR)
model.residual_gate.data.fill_(learned_gate)
