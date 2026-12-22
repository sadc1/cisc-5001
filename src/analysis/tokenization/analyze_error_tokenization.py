import pandas as pd
import numpy as np
from collections import Counter
from transformers import AutoTokenizer
DATASET = "data/tandem_repeats.csv"

PREDICTIONS = (
    "results/finetuned_grover/test_predictions.csv"
)

TOKENIZER_PATH = (
    "results/finetuned_grover/tokenizer"
)

OUTPUT = (
    "results/finetuned_grover/error_tokenization.csv"
)
print("\nLOADING GROVER TOKENIZER")
tokenizer = AutoTokenizer.from_pretrained(
    TOKENIZER_PATH,
    use_fast=True
)
if not tokenizer.is_fast:
    raise RuntimeError(
        "A fast tokenizer is required for offset mapping. "
        "Check that the saved tokenizer supports fast mode."
    )
print("Tokenizer loaded successfully.")
print(f"Vocabulary size: {tokenizer.vocab_size}")
dataset = pd.read_csv(DATASET)
predictions = pd.read_csv(PREDICTIONS)
print("\nLOADING DATA")
# Identify prediction column.
prediction_column = next(
    (
        col for col in [
            "predicted_label",
            "prediction",
            "pred",
            "y_pred"
        ]
        if col in predictions.columns
    ),
    None
)
if prediction_column is None:
    raise ValueError(
        "Could not find predicted-label column. "
        f"Available columns: {list(predictions.columns)}"
    )
if "sequence" not in predictions.columns:
    raise ValueError(
        "Prediction file must contain a sequence column."
    )
# Match predictions to original dataset.
df = predictions.merge(
    dataset,
    on="sequence",
    how="left",
    suffixes=("_prediction", "")
)

if df["label"].isna().any():
    raise ValueError(
        "Some predictions could not be matched to the dataset."
    )

if len(df) != len(predictions):
    raise ValueError("Unexpected number of merged rows.")
df = df[df["label"] == 1].copy()

df["predicted_label"] = df[prediction_column]

df["classification"] = np.where(
    df["predicted_label"] == 1,
    "True Positive",
    "False Negative"
)

print(f"Positive test sequences: {len(df)}")
print(
    "True positives:",
    (df["classification"] == "True Positive").sum()
)
print(
    "False negatives:",
    (df["classification"] == "False Negative").sum()
)
def analyze_repeat_tokenization(sequence, repeat_start, repeat_end):
    sequence = str(sequence).upper()
    # Convert genomic coordinates to sequence-relative
    # coordinates within the 256-bp window.
    start = int(repeat_start)
    end = int(repeat_end)

    if start < 0 or end > len(sequence) or start >= end:
        raise ValueError(
            f"Invalid repeat coordinates: {start}-{end} "
            f"for sequence length {len(sequence)}"
        )

    # Tokenize the complete sequence, retaining context.
    encoded = tokenizer(
        sequence,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False
    )

    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    repeat_tokens = []
    overlap_lengths = []
    boundary_crossing = 0

    for token_id, (token_start, token_end) in zip(
        token_ids, offsets
    ):
        # Ignore special/zero-length offsets.
        if token_start == token_end:
            continue
        # Calculate overlap with annotated repeat region.
        overlap = max(
            0,
            min(token_end, end) - max(token_start, start)
        )
        if overlap > 0:
            repeat_tokens.append(token_id)
            overlap_lengths.append(overlap)
            # Token overlaps repeat but also extends outside it.
            if token_start < start or token_end > end:
                boundary_crossing += 1
    if not repeat_tokens:
        raise ValueError(
            "No tokens overlap the annotated repeat region."
        )
    counts = Counter(repeat_tokens)
    token_count = len(repeat_tokens)
    unique_count = len(counts)
    # Fraction of token occurrences whose token ID appears
    # more than once in this repeat region.
    repeated_fraction = sum(
        count
        for count in counts.values()
        if count > 1
    ) / token_count
    return {
        "repeat_token_count": token_count,
        "average_token_length": np.mean(overlap_lengths),
        "unique_tokens": unique_count,
        "repeated_token_fraction": repeated_fraction,
        "boundary_crossing_tokens": boundary_crossing,
        "repeat_bp": end - start,
        "token_coverage_bp": sum(overlap_lengths)
    }

print("\nANALYZING REPEAT TOKENIZATION")
results = []
for index, row in df.iterrows():
    sequence = row["sequence"]
    # Convert genomic repeat coordinates to positions relative to the sequence window.
    repeat_start_rel = int(row["repeat_start"]) - int(row["start"])
    repeat_end_rel = int(row["repeat_end"]) - int(row["start"])
    features = analyze_repeat_tokenization(
        sequence,
        repeat_start_rel,
        repeat_end_rel
    )
    record = {
        "chrom": row["chrom"],
        "start": row["start"],
        "end": row["end"],
        "motif": row["motif"],
        "motif_length": row["motif_length"],
        "repeat_copies": row["repeat_copies"],
        "gc_fraction": row["gc_fraction"],
        "classification": row["classification"],
        **features
    }
    results.append(record)
    print(
        f"{row['classification']:16s} "
        f"motif={str(row['motif']):14s} "
        f"tokens={features['repeat_token_count']:3d} "
        f"unique={features['unique_tokens']:3d} "
        f"repeated={features['repeated_token_fraction']:.3f}"
    )

results = pd.DataFrame(results)
FEATURES = [
    "repeat_token_count",
    "average_token_length",
    "unique_tokens",
    "repeated_token_fraction",
    "boundary_crossing_tokens"
]

print("\n\nTOKENIZATION FEATURE COMPARISON")
for feature in FEATURES:
    print(f"\n{feature}")
    for group_name in ["True Positive", "False Negative"]:
        group = results[
            results["classification"] == group_name
        ]
        values = group[feature].dropna()
        if len(values) == 0:
            continue
        print(
            f"{group_name:16s} "
            f"n={len(values):3d} "
            f"mean={values.mean():.4f} "
            f"median={values.median():.4f} "
            f"std={values.std():.4f}"
        )
results.to_csv(OUTPUT, index=False)
print("TOKENIZATION ANALYSIS COMPLETE")
print(f"Sequences analyzed: {len(results)}")
print(f"Results saved to: {OUTPUT}")
print(
    "\nIMPORTANT: False-negative group contains only "
    f"{(results['classification'] == 'False Negative').sum()} "
    "sequences. Interpret comparisons descriptively."
)
