
import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from transformers import AutoModel, AutoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR = "results/finetuned_grover"
BASE_MODEL = "./grover/model"
CHECKPOINT = f"{MODEL_DIR}/best_model.pt"

WINDOW_SIZE = 16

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

        pooled = hidden.sum(dim=1) / valid_mask.sum(
            dim=1
        ).clamp(min=1)

        return self.classifier(self.dropout(pooled))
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

def predict(input_ids, special_mask):
    ids = torch.tensor(
        [input_ids],
        dtype=torch.long,
        device=DEVICE
    )

    special = torch.tensor(
        [special_mask],
        dtype=torch.long,
        device=DEVICE
    )

    attention_mask = torch.ones_like(ids)

    with torch.no_grad():
        logits = model(
            input_ids=ids,
            attention_mask=attention_mask,
            special_tokens_mask=special
        )

        probability = torch.softmax(logits, dim=-1)[0, 1]

    return probability.item()

df = pd.read_csv(
    f"{MODEL_DIR}/test_predictions.csv"
)

false_negatives = df[
    (df["true_label"] == 1) &
    (df["predicted_label"] == 0)
].copy()

print("False negatives:", len(false_negatives))

results = []
for _, row in false_negatives.iterrows():

    sequence = row["sequence"]

    repeat_start = int(row["repeat_start"] - row["start"])
    repeat_end = int(row["repeat_end"] - row["start"])

    encoded = tokenizer(
        sequence,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        truncation=True,
        max_length=512
    )

    offsets = encoded["offset_mapping"]
    original_ids = encoded["input_ids"]
    special_mask = encoded["special_tokens_mask"]

    original_probability = predict(
        original_ids,
        special_mask
    )
    print(row["chrom"], row["start"], row["motif"])
    print("Repeat coordinates:", repeat_start, repeat_end)
    print("Original probability:", original_probability)
    # Mask successive windows in the original nucleotide sequence.
    for start in range(0, len(sequence), WINDOW_SIZE):

        end = min(start + WINDOW_SIZE, len(sequence))

        # Skip windows that overlap the annotated repeat.
        if start < repeat_end and end > repeat_start:
            continue

        masked_ids = original_ids.copy()

        masked_token_indices = []

        for i, (token_start, token_end) in enumerate(offsets):

            if special_mask[i] == 1:
                continue

            # Mask tokens overlapping this nucleotide window.
            if token_start < end and token_end > start:
                masked_ids[i] = mask_token_id
                masked_token_indices.append(i)

        if not masked_token_indices:
            continue

        masked_probability = predict(
            masked_ids,
            special_mask
        )

        results.append({
            "chrom": row["chrom"],
            "start": row["start"],
            "motif": row["motif"],
            "repeat_copies": row["repeat_copies"],
            "original_probability": original_probability,
            "window_start": start,
            "window_end": end,
            "masked_probability": masked_probability,
            "probability_change": (
                original_probability - masked_probability
            ),
            "masked_token_count": len(masked_token_indices)
        })

        print(
            f"Window {start:3d}-{end:3d} | "
            f"Masked probability: {masked_probability:.6f} | "
            f"Change: {original_probability - masked_probability:+.6f}"
        )
results_df = pd.DataFrame(results)
output = f"{MODEL_DIR}/sliding_occlusion.csv"
results_df.to_csv(output, index=False)
print("\nSaved:", output)

print("\nMOST INFLUENTIAL WINDOWS")
for motif, group in results_df.groupby("motif"):
    print(f"\nMotif: {motif}")
    print(
        group.sort_values(
            "probability_change",
            ascending=False
        )[
            [
                "window_start",
                "window_end",
                "masked_probability",
                "probability_change"
            ]
        ].head(5).to_string(index=False)
    )
