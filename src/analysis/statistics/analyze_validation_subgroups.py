
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

INPUT = "results/frozen_grover_mxdna/evaluation/validation_predictions.csv"
OUTPUT_DIR = "results/frozen_grover_mxdna/subgroup_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)
df = pd.read_csv(INPUT)

required = [
    "label",
    "repeat_copies",
    "motif_length",
    "gc_fraction",
    "zero_gate_probability",
    "learned_gate_probability",
    "zero_gate_prediction",
    "learned_gate_prediction",
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

print("VALIDATION SUBGROUP ANALYSIS")
print(f"Total validation sequences: {len(df)}")
print(f"Positive examples: {(df.label == 1).sum()}")
print(f"Negative examples: {(df.label == 0).sum()}")

def summarize_group(group, group_name, positive_only=False):
    y = group["label"].astype(int).to_numpy()
    grover_pred = group["zero_gate_prediction"].astype(int).to_numpy()
    mxdna_pred = group["learned_gate_prediction"].astype(int).to_numpy()
    grover_prob = group["zero_gate_probability"].to_numpy()
    mxdna_prob = group["learned_gate_probability"].to_numpy()

    grover_errors = grover_pred != y
    mxdna_errors = mxdna_pred != y

    corrected = grover_errors & ~mxdna_errors
    introduced = ~grover_errors & mxdna_errors

    result = {
        "group": str(group_name),
        "n": len(group),
        "positive": int((y == 1).sum()),
        "negative": int((y == 0).sum()),
        "grover_errors": int(grover_errors.sum()),
        "mxdna_errors": int(mxdna_errors.sum()),
        "corrected_errors": int(corrected.sum()),
        "introduced_errors": int(introduced.sum()),
        "mean_absolute_probability_change": float(
            np.mean(np.abs(mxdna_prob - grover_prob))
        ),
    }

    if positive_only:
        result["grover_recall"] = float((grover_pred == 1).mean())
        result["mxdna_recall"] = float((mxdna_pred == 1).mean())

    else:
        result["grover_accuracy"] = float((grover_pred == y).mean())
        result["mxdna_accuracy"] = float((mxdna_pred == y).mean())

        if len(np.unique(y)) == 2:
            result["grover_auc"] = roc_auc_score(y, grover_prob)
            result["mxdna_auc"] = roc_auc_score(y, mxdna_prob)
        else:
            result["grover_auc"] = np.nan
            result["mxdna_auc"] = np.nan
    return result

def analyze_subgroups(data, column, filename, positive_only=False):
    results = []
    for group_name, group in data.groupby(
        column, observed=True, dropna=True
    ):
        if len(group) == 0:
            continue

        results.append(
            summarize_group(group, group_name, positive_only)
        )

    output = pd.DataFrame(results)
    output.to_csv(
        os.path.join(OUTPUT_DIR, filename),
        index=False
    )

    print(f"\n{filename}")
    print(output.to_string(index=False))
    return output

# Repat copy count subgroup, positive examples only.
positive = df[df["label"] == 1].copy()

positive["copy_group"] = pd.cut(
    positive["repeat_copies"],
    bins=[0, 5, 15, 25, np.inf],
    labels=["2-5 copies", "6-15 copies",
            "16-25 copies", "Over 25 copies"]
)

copy_results = analyze_subgroups(
    positive,
    "copy_group",
    "repeat_copy_subgroups.csv",
    positive_only=True
)

# Motif length subgroup, positive examples only.
positive["motif_group"] = pd.cut(
    positive["motif_length"],
    bins=[0, 2, 5, np.inf],
    labels=["1-2 bp", "3-5 bp", "6+ bp"]
)

motif_results = analyze_subgroups(
    positive,
    "motif_group",
    "motif_length_subgroups.csv",
    positive_only=True
)

# GC content subgroup, omitted from paper. Was originally in the draft but removed.
df["gc_group"] = pd.qcut(
    df["gc_fraction"],
    q=3,
    labels=["Low GC", "Medium GC", "High GC"],
    duplicates="drop"
)

gc_boundaries = pd.DataFrame({
    "quantile": ["Minimum", "33rd percentile",
                 "67th percentile", "Maximum"],
    "gc_fraction": [
        df["gc_fraction"].min(),
        df["gc_fraction"].quantile(1/3),
        df["gc_fraction"].quantile(2/3),
        df["gc_fraction"].max()
    ]
})

gc_boundaries.to_csv(
    os.path.join(OUTPUT_DIR, "gc_group_boundaries.csv"),
    index=False
)

gc_results = analyze_subgroups(
    df,
    "gc_group",
    "gc_content_subgroups.csv"
)

# GROVER model confidence
df["grover_confidence"] = np.maximum(
    df["zero_gate_probability"],
    1 - df["zero_gate_probability"]
)

df["confidence_group"] = pd.cut(
    df["grover_confidence"],
    bins=[0, 0.70, 0.90, 0.99, 1.000001],
    labels=["Below 70%", "70-90%", "90-99%", "99%+"],
    include_lowest=True
)

confidence_results = analyze_subgroups(
    df,
    "confidence_group",
    "grover_confidence_subgroups.csv"
)

high_confidence_errors = df[
    (df["grover_confidence"] >= 0.90) &
    (df["zero_gate_prediction"] != df["label"])
].copy()

high_confidence_errors.to_csv(
    os.path.join(OUTPUT_DIR, "high_confidence_grover_errors.csv"),
    index=False
)

print("\nHIGH-CONFIDENCE GROVER ERRORS")
print(f"Count: {len(high_confidence_errors)}")

# Largest probability subgroups.
df["probability_difference"] = (
    df["learned_gate_probability"] -
    df["zero_gate_probability"]
)

df["absolute_probability_difference"] = (
    df["probability_difference"].abs()
)

largest_changes = df.sort_values(
    "absolute_probability_difference",
    ascending=False
).head(20)

largest_changes.to_csv(
    os.path.join(OUTPUT_DIR, "largest_probability_changes.csv"),
    index=False
)

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "validation_predictions_with_groups.csv"
    ),
    index=False
)

print("SUBGROUP ANALYSIS COMPLETE")
print(f"\nResults saved in: {OUTPUT_DIR}/")
print("""
Files created:
  repeat_copy_subgroups.csv
  motif_length_subgroups.csv
  gc_content_subgroups.csv
  gc_group_boundaries.csv
  grover_confidence_subgroups.csv
  high_confidence_grover_errors.csv
  largest_probability_changes.csv
  validation_predictions_with_groups.csv
""")
