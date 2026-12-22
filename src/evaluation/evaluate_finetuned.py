
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
MODEL_PATH = "./grover/model"
CHECKPOINT_PATH = "results/finetuned_grover/best_model.pt"
TOKENIZER_PATH = "results/finetuned_grover/tokenizer"
TEST_PATH = "data/splits/test.csv"
OUTPUT_DIR = "results/finetuned_grover"

BATCH_SIZE = 16
MAX_LENGTH = 512

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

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

        valid_mask = (
            attention_mask.bool() &
            ~special_tokens_mask.bool()
        )

        valid_mask = valid_mask.unsqueeze(-1)

        hidden = hidden * valid_mask

        summed = hidden.sum(dim=1)
        counts = valid_mask.sum(dim=1).clamp(min=1)

        pooled = summed / counts

        pooled = self.dropout(pooled)

        return self.classifier(pooled)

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

print("FINE-TUNED GROVER — FINAL TEST EVALUATION")
print("Device:", DEVICE)
print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

print("Loading test dataset...")

test_dataset = SequenceDataset(TEST_PATH)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_batch
)

print("Test sequences:", len(test_dataset))

print("\nLoading best checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = GROVERClassifier(MODEL_PATH).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint epoch:", checkpoint["epoch"])
print("Best validation ROC-AUC:", checkpoint["best_validation_auc"])

all_labels = []
all_probabilities = []

print("\nGenerating test predictions...")
with torch.no_grad():
    for batch in test_loader:

        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        special_tokens_mask = batch["special_tokens_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        logits = model(
            input_ids,
            attention_mask,
            special_tokens_mask
        )

        probabilities = torch.softmax(
            logits,
            dim=1
        )[:, 1]

        all_labels.extend(labels.cpu().numpy())
        all_probabilities.extend(probabilities.cpu().numpy())

y_true = np.array(all_labels)
y_prob = np.array(all_probabilities)

y_pred = (y_prob >= 0.5).astype(int)

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
roc_auc = roc_auc_score(y_true, y_prob)

cm = confusion_matrix(y_true, y_pred)
print("FINAL TEST RESULTS")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1:        {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)
print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "TRF-unannotated",
            "Tandem repeat"
        ]
    )
)
os.makedirs(OUTPUT_DIR, exist_ok=True)
results = pd.DataFrame([{
    "accuracy": accuracy,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "roc_auc": roc_auc,
    "tn": cm[0, 0],
    "fp": cm[0, 1],
    "fn": cm[1, 0],
    "tp": cm[1, 1],
    "checkpoint_epoch": checkpoint["epoch"]
}])
results.to_csv(
    os.path.join(OUTPUT_DIR, "final_test_results.csv"),
    index=False
)
predictions = test_dataset.df.copy()
predictions["true_label"] = y_true
predictions["predicted_label"] = y_pred
predictions["positive_probability"] = y_prob
predictions["correct"] = y_true == y_pred

predictions.to_csv(
    os.path.join(OUTPUT_DIR, "test_predictions.csv"),
    index=False
)

print("\nSaved:")
print(os.path.join(OUTPUT_DIR, "final_test_results.csv"))
print(os.path.join(OUTPUT_DIR, "test_predictions.csv"))
