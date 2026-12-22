
import pandas as pd
import numpy as np
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "results/finetuned_grover/tokenizer"
)
df = pd.read_csv(
    "results/finetuned_grover/test_predictions.csv"
)
df = df[
    (df["true_label"] == 1) &
    (df["repeat_copies"] >= 2) &
    (df["repeat_copies"] <= 5)
].copy()
results = []
for _, row in df.iterrows():
    sequence = row["sequence"]
    repeat_start = int(row["repeat_start"] - row["start"])
    repeat_end = int(row["repeat_end"] - row["start"])
    encoded = tokenizer(
        sequence,
        return_offsets_mapping=True,
        add_special_tokens=False
    )
    tokens = tokenizer.convert_ids_to_tokens(
        encoded["input_ids"]
    )
    offsets = encoded["offset_mapping"]
    repeat_tokens = []
    for token, (start, end) in zip(tokens, offsets):
        if start < repeat_end and end > repeat_start:
            repeat_tokens.append({
                "token": token,
                "length": end - start
            })

    token_strings = [x["token"] for x in repeat_tokens]
    token_count = len(token_strings)
    unique_count = len(set(token_strings))
    repeated_fraction = (
        1 - unique_count / token_count
        if token_count else 0
    )
    results.append({
        "chrom": row["chrom"],
        "motif": row["motif"],
        "motif_length": row["motif_length"],
        "repeat_copies": row["repeat_copies"],
        "correct": row["correct"],
        "probability": row["positive_probability"],
        "token_count": token_count,
        "unique_tokens": unique_count,
        "repeated_token_fraction": repeated_fraction,
        "average_token_length": np.mean(
            [x["length"] for x in repeat_tokens]
        ) if repeat_tokens else 0,
        "tokens": " ".join(token_strings)
    })

result = pd.DataFrame(results)

print("\nGROUP COMPARISON"))
for correct, group in result.groupby("correct"):
    name = "TRUE POSITIVES" if correct else "FALSE NEGATIVES"
    print(f"\n{name} (n={len(group)})")
    print(
        group[
            [
                "token_count",
                "unique_tokens",
                "repeated_token_fraction",
                "average_token_length",
                "motif_length"
            ]
        ].describe().round(3)
    )

print("\nINDIVIDUAL REPEATS")
print(
    result[
        [
            "chrom",
            "motif",
            "repeat_copies",
            "correct",
            "probability",
            "token_count",
            "unique_tokens",
            "repeated_token_fraction",
            "tokens"
        ]
    ].to_string(index=False)
)
result.to_csv(
    "results/finetuned_grover/low_copy_tokenization_comparison.csv",
    index=False
)
