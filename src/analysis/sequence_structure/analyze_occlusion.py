
import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from transformers import AutoModel, AutoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = "results/finetuned_grover"
BASE_MODEL = "./grover/model"
CHECKPOINT = f"{MODEL_DIR}/best_model.pt"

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
    def forward(self, input_ids, attention_mask, special_tokens_mask):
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
        logits = self.classifier(pooled)
        return logits

tokenizer = AutoTokenizer.from_pretrained(
    f"{MODEL_DIR}/tokenizer"
)
model = GROVERClassifier(BASE_MODEL)
checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()
mask_token_id = tokenizer.mask_token_id
if mask_token_id is None:
    raise ValueError("Tokenizer does not have a MASK token.")
# Load low copy examples
df = pd.read_csv(
    f"{MODEL_DIR}/test_predictions.csv"
)
low_copy = df[
    (df["true_label"] == 1) &
    (df["repeat_copies"] >= 2) &
    (df["repeat_copies"] < 5)
].copy()
print("Examples:", len(low_copy))
# Predict one sequence under a certain condition
def predict(input_ids, special_tokens_mask):
    input_ids = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=DEVICE
    )
    special_tokens_mask = torch.tensor(
        [special_tokens_mask],
        dtype=torch.long,
        device=DEVICE
    )
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            special_tokens_mask=special_tokens_mask
        )
        probability = torch.softmax(logits, dim=-1)[0, 1].item()
    return probability

results = []
for _, row in low_copy.iterrows():
    sequence = row["sequence"]
    repeat_start = int(row["repeat_start"] - row["start"])
    repeat_end = int(row["repeat_end"] - row["start"])
    encoded = tokenizer(
        sequence,
        truncation=True,
        max_length=512,
        return_offsets_mapping=True,
        return_special_tokens_mask=True
    )
    offsets = encoded["offset_mapping"]
    original_ids = encoded["input_ids"]
    special_mask = encoded["special_tokens_mask"]
    repeat_token_mask = [
        (
            special_mask[i] == 0 and
            offsets[i][0] < repeat_end and
            offsets[i][1] > repeat_start
        )
        for i in range(len(original_ids))
    ]
    outside_token_mask = [
        special_mask[i] == 0 and not repeat_token_mask[i]
        for i in range(len(original_ids))
    ]
    # Original sequence
    original_probability = predict(
        original_ids,
        special_mask
    )
    # Mask only repeat-overlapping tokens
    repeat_masked_ids = original_ids.copy()
    for i, is_repeat in enumerate(repeat_token_mask):
        if is_repeat:
            repeat_masked_ids[i] = mask_token_id
    repeat_masked_probability = predict(
        repeat_masked_ids,
        special_mask
    )
    # Mask all non-repeat sequence tokens
    context_masked_ids = original_ids.copy()
    for i, is_outside in enumerate(outside_token_mask):
        if is_outside:
            context_masked_ids[i] = mask_token_id
    context_masked_probability = predict(
        context_masked_ids,
        special_mask
    )
    results.append({
        "chrom": row["chrom"],
        "start": row["start"],
        "motif": row["motif"],
        "repeat_copies": row["repeat_copies"],
        "motif_length": row["motif_length"],
        "original_correct": row["correct"],
        "original_probability": original_probability,
        "repeat_masked_probability": repeat_masked_probability,
        "context_masked_probability": context_masked_probability,
        "repeat_mask_effect": (
            original_probability - repeat_masked_probability
        ),
        "context_mask_effect": (
            original_probability - context_masked_probability
        ),
        "repeat_token_count": sum(repeat_token_mask),
        "outside_token_count": sum(outside_token_mask)
    })
    print(
        f"{row['chrom']} | {row['motif']} | "
        f"Original: {original_probability:.4f} | "
        f"Repeat masked: {repeat_masked_probability:.4f} | "
        f"Context masked: {context_masked_probability:.4f}"
    )
results_df = pd.DataFrame(results)
output_path = f"{MODEL_DIR}/low_copy_occlusion.csv"
results_df.to_csv(output_path, index=False)
print("OCCLUSION RESULTS")
for column in [
    "original_probability",
    "repeat_masked_probability",
    "context_masked_probability",
    "repeat_mask_effect",
    "context_mask_effect"
]:
    print(f"\n{column}")
    print(
        results_df.groupby("original_correct")[column]
        .agg(["count", "mean", "median", "std"])
        .rename(index={
            False: "False negative",
            True: "True positive"
        })
    )
print("\nSaved:", output_path)
