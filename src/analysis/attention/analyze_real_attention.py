
import torch
import pandas as pd
import numpy as np

from transformers import AutoModel, AutoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR = "results/finetuned_grover"
CHECKPOINT = f"{MODEL_DIR}/best_model.pt"
tokenizer = AutoTokenizer.from_pretrained(
    f"{MODEL_DIR}/tokenizer"
)

encoder = AutoModel.from_pretrained(
    "./grover/model",
    add_pooling_layer=False,
    attn_implementation="eager"
)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)

encoder_state = {
    key.replace("encoder.", "", 1): value
    for key, value in checkpoint["model_state_dict"].items()
    if key.startswith("encoder.")
}

encoder.load_state_dict(encoder_state)
encoder.to(DEVICE)
encoder.eval()
df = pd.read_csv(
    "results/finetuned_grover/test_predictions.csv"
)

# Keep positive examples with 2–5 repeat copies.
low_copy = df[
    (df["true_label"] == 1) &
    (df["repeat_copies"] >= 2) &
    (df["repeat_copies"] < 5)
].copy()

print("Low-copy positive examples:", len(low_copy))
print("False negatives:", (~low_copy["correct"]).sum())
print("True positives:", low_copy["correct"].sum())

results = []
for row_index, row in low_copy.iterrows():

    sequence = row["sequence"]

    # Convert genomic repeat coordinates to window coordinates.
    repeat_start = int(row["repeat_start"] - row["start"])
    repeat_end = int(row["repeat_end"] - row["start"])

    encoded = tokenizer(
        sequence,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=512
    )

    offsets = encoded.pop("offset_mapping")[0].numpy()

    token_ids = encoded["input_ids"][0].tolist()

    special_ids = set(tokenizer.all_special_ids)

    valid = np.array([
        token_id not in special_ids
        for token_id in token_ids
    ])

    # Identify tokens overlapping the annotated repeat.
    repeat_mask = np.array([
        valid[i] and
        offsets[i][0] < repeat_end and
        offsets[i][1] > repeat_start
        for i in range(len(offsets))
    ])

    outside_mask = valid & ~repeat_mask

    inputs = {
        key: value.to(DEVICE)
        for key, value in encoded.items()
    }

    with torch.no_grad():
        outputs = encoder(
            **inputs,
            output_attentions=True,
            return_dict=True
        )

    # Shape per layer:
    # [heads, query_tokens, key_tokens]
    attentions = [
        attention[0].cpu().numpy()
        for attention in outputs.attentions
    ]

    # Store measurements for each layer.
    for layer_index, attention in enumerate(attentions):

        # Average across attention heads.
        attention = attention.mean(axis=0)

        # Attention rows = query tokens.
        # Attention columns = key tokens.

        # Attention directed toward repeat tokens,
        # averaged across all non-special query tokens.
        attention_to_repeat = attention[
            valid
        ][:, repeat_mask].sum(axis=1).mean()

        # Attention from outside tokens toward repeat tokens.
        if outside_mask.sum() > 0:
            attention_outside_to_repeat = attention[
                outside_mask
            ][:, repeat_mask].sum(axis=1).mean()
        else:
            attention_outside_to_repeat = np.nan

        # Attention from repeat tokens toward repeat tokens.
        attention_within_repeat = attention[
            repeat_mask
        ][:, repeat_mask].sum(axis=1).mean()

        results.append({
            "row_index": row_index,
            "chrom": row["chrom"],
            "repeat_copies": row["repeat_copies"],
            "motif": row["motif"],
            "motif_length": row["motif_length"],
            "correct": row["correct"],
            "positive_probability": row["positive_probability"],
            "layer": layer_index + 1,
            "attention_to_repeat": attention_to_repeat,
            "attention_outside_to_repeat": attention_outside_to_repeat,
            "attention_within_repeat": attention_within_repeat,
            "repeat_token_count": int(repeat_mask.sum()),
            "outside_token_count": int(outside_mask.sum())
        })

    print(
        f"Processed {row['chrom']} "
        f"{row['start']} | "
        f"{'TP' if row['correct'] else 'FN'}"
    )
attention_df = pd.DataFrame(results)
output_path = (
    "results/finetuned_grover/low_copy_attention.csv"
)

attention_df.to_csv(output_path, index=False)
print("ATTENTION COMPARISON: LOW-COPY REPEATS")
for metric in [
    "attention_to_repeat",
    "attention_outside_to_repeat",
    "attention_within_repeat"
]:
    print(f"\n{metric.upper()}")
    summary = (
        attention_df[
            attention_df["layer"].isin([10, 11, 12])
        ]
        .groupby("correct")[metric]
        .agg(["count", "mean", "std"])
    )

    summary.index = [
        "False negative" if not value else "True positive"
        for value in summary.index
    ]

    print(summary)
print("LAYER-BY-LAYER ATTENTION TO REPEAT")
comparison = attention_df.pivot_table(
    index="layer",
    columns="correct",
    values="attention_to_repeat",
    aggfunc="mean"
)
comparison = comparison.rename(columns={
    False: "False negative",
    True: "True positive"
})
print(comparison.round(4))
print(f"\nSaved results to: {output_path}")
