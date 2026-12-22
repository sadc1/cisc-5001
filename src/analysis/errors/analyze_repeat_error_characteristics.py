import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu
DATASET = "data/tandem_repeats.csv"
PREDICTIONS = "results/finetuned_grover/test_predictions.csv"

OUTPUT = "results/finetuned_grover/repeat_error_characteristics.csv"

FEATURES = [
    "repeat_copies",
    "motif_length",
    "repeat_region_length",
    "gc_fraction"
]
dataset = pd.read_csv(DATASET)
predictions = pd.read_csv(PREDICTIONS)

print("\nREPEAT ERROR CHARACTERISTICS")
print(f"Dataset rows: {len(dataset)}")
print(f"Prediction rows: {len(predictions)}")
def find_column(data, candidates, description):

    for column in candidates:
        if column in data.columns:
            return column

    raise ValueError(
        f"Could not identify {description}.\n"
        f"Available columns: {list(data.columns)}\n"
        f"Expected one of: {candidates}"
    )

prediction_column = find_column(
    predictions,
    ["predicted_label", "prediction", "pred", "y_pred"],
    "predicted-label column"
)
if "sequence" in predictions.columns:
    # Match using the DNA sequence.
    if predictions["sequence"].duplicated().any():
        raise ValueError("Duplicate sequences in predictions.")

    if dataset["sequence"].duplicated().any():
        raise ValueError("Duplicate sequences in dataset.")

    df = predictions.merge(
        dataset,
        on="sequence",
        how="left",
        suffixes=("_prediction", "")
    )

elif all(
    col in predictions.columns
    for col in ["chrom", "start", "end"]
):
    # Alternatively, match using genomic coordinates.
    keys = ["chrom", "start", "end"]
    df = predictions.merge(
        dataset,
        on=keys,
        how="left",
        suffixes=("_prediction", "")
    )

else:

    raise ValueError(
        "Predictions must contain either sequence or "
        "chrom, start, and end columns to match the dataset.\n"
        f"Available columns: {list(predictions.columns)}"
    )

if df["label"].isna().any():
    raise ValueError(
        "Some predictions could not be matched to the dataset."
    )

if len(df) != len(predictions):
    raise ValueError("Unexpected number of merged rows.")
# Only analyze actual tandem repeats.
positive = df[df["label"] == 1].copy()
positive["predicted_label"] = positive[prediction_column]
# True positives and false negatives.
positive["classification"] = np.where(
    positive["predicted_label"] == 1,
    "True Positive",
    "False Negative"
)

# Repeat-region length.
positive["repeat_region_length"] = (
    positive["repeat_end"] - positive["repeat_start"]
)
tp = positive[positive["classification"] == "True Positive"]
fn = positive[positive["classification"] == "False Negative"]
print("\nCLASSIFICATION COUNTS")
print(f"Actual positive test sequences: {len(positive)}")
print(f"True positives: {len(tp)}")
print(f"False negatives: {len(fn)}")
print(f"Recall: {len(tp) / len(positive):.4f}")

print("\nFEATURE COMPARISON")
for feature in FEATURES:
    print(f"\n{feature}")
    for name, group in [
        ("True Positive", tp),
        ("False Negative", fn)
    ]:
        values = group[feature].dropna()
        print(
            f"{name:16s} "
            f"n={len(values):3d} "
            f"mean={values.mean():10.4f} "
            f"median={values.median():10.4f} "
            f"std={values.std():10.4f} "
            f"min={values.min():10.4f} "
            f"max={values.max():10.4f}"
        )
print("\nSTATISTICAL COMPARISONS")
print(
    "Exploratory Mann-Whitney U tests comparing "
    "true positives against false negatives."
)
results = []
for feature in FEATURES:
    tp_values = tp[feature].dropna()
    fn_values = fn[feature].dropna()
    if len(tp_values) == 0 or len(fn_values) == 0:
        continue
    if len(fn_values) < 2:
        print(
            f"\n{feature}: Too few false negatives "
            "for a meaningful group comparison."
        )
        continue

    statistic, p_value = mannwhitneyu(
        tp_values,
        fn_values,
        alternative="two-sided"
    )

    results.append({
        "feature": feature,
        "TP_median": tp_values.median(),
        "FN_median": fn_values.median(),
        "TP_mean": tp_values.mean(),
        "FN_mean": fn_values.mean(),
        "mannwhitney_p": p_value
    })

results_df = pd.DataFrame(results)
if not results_df.empty:
    print("\n")
    print(results_df.round(5).to_string(index=False))
print("\nRECALL BY REPEAT COPY COUNT")
bins = [0, 5, 10, 20, np.inf]
labels = ["2–5", "5–10", "10–20", "20+"]
positive["copy_group"] = pd.cut(
    positive["repeat_copies"],
    bins=bins,
    labels=labels,
    right=False
)
copy_summary = positive.groupby(
    "copy_group",
    observed=False
).agg(
    sequences=("label", "size"),
    correctly_classified=("predicted_label", "sum"),
    mean_motif_length=("motif_length", "mean"),
    mean_repeat_length=("repeat_region_length", "mean")
)
copy_summary["recall"] = (
    copy_summary["correctly_classified"]
    / copy_summary["sequences"]
)
print(copy_summary.round(4).to_string())

print("\nFALSE NEGATIVE DETAILS")
columns = [
    "chrom",
    "start",
    "end",
    "motif",
    "motif_length",
    "repeat_copies",
    "repeat_region_length",
    "gc_fraction"
]
print(fn[columns].to_string(index=False))
positive.to_csv(OUTPUT, index=False)
print(f"\nSaved detailed results to: {OUTPUT}")
