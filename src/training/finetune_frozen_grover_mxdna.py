import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

import finetune_grover_mxdna as experiment

OUTPUT_DIR = "results/frozen_grover_mxdna"
TRAIN_PATH = "data/splits/train.csv"
VAL_PATH = "data/splits/validation.csv"

EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 5

SEED = 42
DEVICE = experiment.DEVICE

os.makedirs(OUTPUT_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("LOADING GROVER TOKENIZER")

experiment.tokenizer = experiment.AutoTokenizer.from_pretrained(
    experiment.TOKENIZER_PATH
)

train_dataset = experiment.SequenceDataset(TRAIN_PATH)
val_dataset = experiment.SequenceDataset(VAL_PATH)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=experiment.collate_batch
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=experiment.collate_batch
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("INITIALIZING FROZEN GROVER + MXDNA")

model = experiment.GROVERMxDNAClassifier(
    experiment.GROVER_PATH,
    experiment.GROVER_CHECKPOINT,
    experiment.MXDNA_PATH
)

model.to(DEVICE)

# Freeze all parameters
for parameter in model.parameters():
    parameter.requires_grad = False

# Keep only two integration layers and mixing weight unfrozen
for parameter in model.grover_to_mxdna.parameters():
    parameter.requires_grad = True

for parameter in model.mxdna_to_grover.parameters():
    parameter.requires_grad = True

model.residual_gate.requires_grad = True

# Keep the pretrained model in evaluation mode. Gradients still flow through frozen layers to the trainable projection layers.
model.eval()
trainable_parameters = [
    parameter
    for parameter in model.parameters()
    if parameter.requires_grad
]

trainable_count = sum(
    parameter.numel()
    for parameter in trainable_parameters
)

total_count = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("\nPARAMETER SUMMARY")
print("Total parameters:", f"{total_count:,}")
print("Trainable parameters:", f"{trainable_count:,}")
print(
    "Frozen parameters:",
    f"{total_count - trainable_count:,}"
)

print("\nTrainable components:")
print("  grover_to_mxdna")
print("  mxdna_to_grover")
print("  residual_gate")

print("\nFrozen components:")
print("  GROVER encoder")
print("  GROVER classifier")
print("  MxDNA conversion layer")

print("\nInitial residual gate:", model.residual_gate.item())
optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)
criterion = nn.CrossEntropyLoss()

def calculate_metrics(labels, probabilities):

    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    return {
        "accuracy": accuracy_score(
            labels, predictions
        ),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "f1": f1_score(
            labels, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            labels, probabilities
        )
    }

def train_one_epoch():

    # Keep GROVER dropout and MxDNA conversion disabled.
    model.eval()

    total_loss = 0.0
    all_labels = []
    all_probabilities = []

    for batch in train_loader:

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        special_tokens_mask = batch[
            "special_tokens_mask"
        ].to(DEVICE)

        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        logits = model(
            input_ids,
            attention_mask,
            special_tokens_mask
        )

        loss = criterion(logits, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        probabilities = torch.softmax(
            logits.detach(),
            dim=1
        )[:, 1]

        all_labels.extend(labels.cpu().numpy())
        all_probabilities.extend(
            probabilities.cpu().numpy()
        )

    average_loss = total_loss / len(train_dataset)

    metrics = calculate_metrics(
        all_labels,
        all_probabilities
    )

    return average_loss, metrics

def validate():

    model.eval()

    total_loss = 0.0
    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for batch in val_loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            special_tokens_mask = batch[
                "special_tokens_mask"
            ].to(DEVICE)

            labels = batch["labels"].to(DEVICE)

            logits = model(
                input_ids,
                attention_mask,
                special_tokens_mask
            )

            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[:, 1]

            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    average_loss = total_loss / len(val_dataset)

    metrics = calculate_metrics(
        all_labels,
        all_probabilities
    )

    return average_loss, metrics

print("\n" + "=" * 70)
print("FROZEN GROVER + MXDNA TRAINING")
print("=" * 70)
best_auc = -float("inf")
best_epoch = 0
patience_counter = 0

history = []

for epoch in range(1, EPOCHS + 1):

    train_loss, train_metrics = train_one_epoch()

    val_loss, val_metrics = validate()

    current_gate = model.residual_gate.item()

    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_metrics["accuracy"],
        "train_f1": train_metrics["f1"],
        "train_auc": train_metrics["roc_auc"],
        "val_loss": val_loss,
        "val_accuracy": val_metrics["accuracy"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_f1": val_metrics["f1"],
        "val_auc": val_metrics["roc_auc"],
        "residual_gate": current_gate
    }

    history.append(row)

    print(
        f"\nEpoch {epoch:02d}/{EPOCHS}"
    )

    print(
        f"Train loss: {train_loss:.6f} | "
        f"Train AUC: {train_metrics['roc_auc']:.6f}"
    )

    print(
        f"Val loss:   {val_loss:.6f} | "
        f"Val accuracy: {val_metrics['accuracy']:.4f} | "
        f"Val F1: {val_metrics['f1']:.4f} | "
        f"Val AUC: {val_metrics['roc_auc']:.6f}"
    )

    print(
        f"Residual gate: {current_gate:.8f}"
    )

    # Save best checkpoint.
    if val_metrics["roc_auc"] > best_auc:

        best_auc = val_metrics["roc_auc"]
        best_epoch = epoch
        patience_counter = 0

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "best_validation_auc": best_auc,
                "residual_gate": current_gate,
                "trainable_parameters": [
                    name
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                ]
            },
            os.path.join(
                OUTPUT_DIR,
                "best_model.pt"
            )
        )

        print("Saved new best checkpoint.")

    else:

        patience_counter += 1

        print(
            f"No validation AUC improvement: "
            f"{patience_counter}/{PATIENCE}"
        )

    # Save history after every epoch.
    pd.DataFrame(history).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "training_history.csv"
        ),
        index=False
    )

    if patience_counter >= PATIENCE:

        print("\nEarly stopping.")
        break

print("TRAINING COMPLETED")
print("Best epoch:", best_epoch)
print("Best validation AUC:", f"{best_auc:.6f}")
print("\nBest checkpoint:")
print(
    os.path.join(
        OUTPUT_DIR,
        "best_model.pt"
    )
)

print("\nFinal training history:")
print(
    pd.DataFrame(history).to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print("\nOutput directory:", OUTPUT_DIR)
