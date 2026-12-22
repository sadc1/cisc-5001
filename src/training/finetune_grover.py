import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

MODEL_PATH = "./grover/model"
TRAIN_PATH = "data/splits/train.csv"
VAL_PATH = "data/splits/validation.csv"
OUTPUT_DIR = "results/finetuned_grover"

MAX_LENGTH = 512
BATCH_SIZE = 16
EPOCHS = 10

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

PATIENCE = 3
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

class SequenceDataset(Dataset):

    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

        self.sequences = self.df["sequence"].tolist()
        self.labels = self.df["label"].astype(int).tolist()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return {
            "sequence": self.sequences[index],
            "label": self.labels[index]
        }

class GROVERClassifier(nn.Module):

    def __init__(self, model_path):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_path,
            add_pooling_layer=False
        )

        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(0.1)

        self.classifier = nn.Linear(hidden_size, 2)

    def forward(
        self,
        input_ids,
        attention_mask,
        special_tokens_mask
    ):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden = outputs.last_hidden_state

        # Exclude padding, CLS, and SEP tokens.
        valid_mask = (
            attention_mask.bool() &
            ~special_tokens_mask.bool()
        )

        valid_mask = valid_mask.unsqueeze(-1)

        hidden = hidden * valid_mask

        # Mean pooling over sequence tokens.
        summed = hidden.sum(dim=1)

        counts = valid_mask.sum(dim=1).clamp(min=1)

        pooled = summed / counts

        pooled = self.dropout(pooled)

        logits = self.classifier(pooled)

        return logits

def collate_batch(batch):

    sequences = [item["sequence"] for item in batch]

    labels = torch.tensor(
        [item["label"] for item in batch],
        dtype=torch.long
    )

    encoded = tokenizer(
        sequences,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
        return_special_tokens_mask=True
    )

    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "special_tokens_mask": encoded["special_tokens_mask"],
        "labels": labels
    }

def evaluate(model, loader, criterion):

    model.eval()

    all_labels = []
    all_probabilities = []
    total_loss = 0

    with torch.no_grad():

        for batch in loader:

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            special_tokens_mask = batch["special_tokens_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            logits = model(
                input_ids,
                attention_mask,
                special_tokens_mask
            )

            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)

            probabilities = torch.softmax(logits, dim=1)[:, 1]

            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    predictions = (
        np.array(all_probabilities) >= 0.5
    ).astype(int)

    metrics = {
        "loss": total_loss / len(loader.dataset),
        "accuracy": accuracy_score(all_labels, predictions),
        "precision": precision_score(
            all_labels, predictions, zero_division=0
        ),
        "recall": recall_score(
            all_labels, predictions, zero_division=0
        ),
        "f1": f1_score(
            all_labels, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            all_labels, all_probabilities
        )
    }

    return metrics

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("GROVER FINE-TUNING")
print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Loading datasets...")

train_dataset = SequenceDataset(TRAIN_PATH)
val_dataset = SequenceDataset(VAL_PATH)

print("Training sequences:", len(train_dataset))
print("Validation sequences:", len(val_dataset))

print("\nCreating data loaders...")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_batch
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_batch
)

print("\nLoading GROVER classification model...")

model = GROVERClassifier(MODEL_PATH).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

total_steps = len(train_loader) * EPOCHS

warmup_steps = int(total_steps * WARMUP_RATIO)

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)

print("\nMODEL CONFIGURATION")
print("Maximum sequence length:", MAX_LENGTH)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Warmup steps:", warmup_steps)
print("Early stopping patience:", PATIENCE)

print("\nStarting training...")

best_auc = -1
best_epoch = 0
epochs_without_improvement = 0

history = []

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0

    for batch in train_loader:

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        special_tokens_mask = batch["special_tokens_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        optimizer.zero_grad()

        logits = model(
            input_ids,
            attention_mask,
            special_tokens_mask
        )

        loss = criterion(logits, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()
        scheduler.step()

        total_train_loss += loss.item() * labels.size(0)

    train_loss = total_train_loss / len(train_dataset)

    val_metrics = evaluate(
        model,
        val_loader,
        criterion
    )

    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print(f"Training loss:   {train_loss:.4f}")
    print(f"Validation loss: {val_metrics['loss']:.4f}")
    print(f"Accuracy:        {val_metrics['accuracy']:.4f}")
    print(f"Precision:       {val_metrics['precision']:.4f}")
    print(f"Recall:          {val_metrics['recall']:.4f}")
    print(f"F1:              {val_metrics['f1']:.4f}")
    print(f"ROC-AUC:         {val_metrics['roc_auc']:.4f}")

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        **val_metrics
    })

    if val_metrics["roc_auc"] > best_auc:

        best_auc = val_metrics["roc_auc"]
        best_epoch = epoch + 1
        epochs_without_improvement = 0

        checkpoint_path = os.path.join(
            OUTPUT_DIR,
            "best_model.pt"
        )

        torch.save(
            {
                "epoch": best_epoch,
                "model_state_dict": model.state_dict(),
                "best_validation_auc": best_auc,
                "model_path": MODEL_PATH,
                "max_length": MAX_LENGTH
            },
            checkpoint_path
        )

        print("\nBest model checkpoint saved.")

    else:

        epochs_without_improvement += 1

        print(
            "\nNo validation ROC-AUC improvement:",
            epochs_without_improvement,
            "/",
            PATIENCE
        )

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


history_df = pd.DataFrame(history)

history_df.to_csv(
    os.path.join(OUTPUT_DIR, "training_history.csv"),
    index=False
)

tokenizer.save_pretrained(
    os.path.join(OUTPUT_DIR, "tokenizer")
)

print("FINE-TUNING COMPLETED")
print("Best epoch:", best_epoch)
print("Best validation ROC-AUC:", round(best_auc, 4))

print("\nSaved files:")
print(os.path.join(OUTPUT_DIR, "best_model.pt"))
print(os.path.join(OUTPUT_DIR, "training_history.csv"))
print(os.path.join(OUTPUT_DIR, "tokenizer"))
