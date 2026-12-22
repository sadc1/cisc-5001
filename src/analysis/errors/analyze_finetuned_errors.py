
import pandas as pd
import numpy as np
from transformers import AutoTokenizer

TOKENIZER_PATH = "results/finetuned_grover/tokenizer"

PREDICTIONS_PATH = (
    "results/finetuned_grover/test_predictions.csv"
)

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

df = pd.read_csv(PREDICTIONS_PATH)

# Only positive sequences with 2–5 repeat copies.
subset = df[
    (df["true_label"] == 1) &
    (df["repeat_copies"] >= 2) &
    (df["repeat_copies"] < 5)
].copy()

def analyze_repeat(row):
    sequence = row["sequence"]

    # Repeat coordinates relative to the sequence window.
    repeat_start = int(row["repeat_start"] - row["start"])
    repeat_end = int(row["repeat_end"] - row["start"])

    encoded = tokenizer(
        sequence,
        return_offsets_mapping=True,
        add_special_tokens=True
    )

    tokens = tokenizer.convert_ids_to_tokens(
        encoded["input_ids"]
    )

    offsets = encoded["offset_mapping"]

    repeat_tokens = []

    for token, (start, end) in zip(tokens, offsets):

        if end <= start:
            continue

        # Include tokens overlapping the annotated repeat.
        if start < repeat_end and end > repeat_start:
            repeat_tokens.append(token)

    token_lengths = [
        len(token.replace("##", ""))
        for token in repeat_tokens
    ]

    token_counts = pd.Series(repeat_tokens).value_counts()

    repeated_fraction = (
        sum(count for count in token_counts if count > 1)
        / len(repeat_tokens)
        if repeat_tokens else 0
    )

    return {
        "repeat_token_count": len(repeat_tokens),
        "unique_tokens": len(set(repeat_tokens)),
        "average_token_length": (
            np.mean(token_lengths) if token_lengths else 0
        ),
        "repeated_token_fraction": repeated_fraction,
        "tokens": " ".join(repeat_tokens)
    }


results = subset.apply(
    lambda row: pd.Series(analyze_repeat(row)),
    axis=1
)

subset = pd.concat([subset, results], axis=1)

subset["prediction_group"] = subset["correct"].map({
    True: "True positive",
    False: "False negative"
})

print("LOW-COPY REPEAT TOKENIZATION")
summary = subset.groupby("prediction_group").agg(
    sequences=("sequence", "count"),
    mean_token_count=("repeat_token_count", "mean"),
    mean_unique_tokens=("unique_tokens", "mean"),
    mean_token_length=("average_token_length", "mean"),
    mean_repeated_fraction=("repeated_token_fraction", "mean")
)

print(summary.to_string())
print("\nFALSE NEGATIVE TOKENIZATIONS")
print(
    subset.loc[
        ~subset["correct"],
        [
            "motif",
            "repeat_copies",
            "repeat_token_count",
            "unique_tokens",
            "repeated_token_fraction",
            "tokens",
            "positive_probability"
        ]
    ].to_string(index=False)
)

print("\nEXAMPLE TRUE POSITIVES")
print(
    subset.loc[
        subset["correct"],
        [
            "motif",
            "repeat_copies",
            "repeat_token_count",
            "unique_tokens",
            "repeated_token_fraction",
            "tokens"
        ]
    ].head(10).to_string(index=False)
)

subset.to_csv(
    "results/finetuned_grover/low_copy_tokenization.csv",
    index=False
)

print("\nSaved low-copy tokenization analysis.")
