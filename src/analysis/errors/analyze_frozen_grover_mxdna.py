import os
import numpy as np
import pandas as pd

from scipy.stats import binomtest, norm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
INPUT = (
    "results/frozen_grover_mxdna/evaluation/"
    "test_predictions.csv"
)

OUTPUT_DIR = "results/frozen_grover_mxdna/statistical_analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

N_BOOTSTRAP = 10000
SEED = 42
print("FROZEN GROVER + MXDNA: PAIRED STATISTICAL ANALYSIS")
df = pd.read_csv(INPUT)
y = df["label"].to_numpy()
p_mxdna = df["learned_gate_probability"].to_numpy()
p_grover = df["zero_gate_probability"].to_numpy()
pred_mxdna = df["learned_gate_prediction"].to_numpy()
pred_grover = df["zero_gate_prediction"].to_numpy()

assert len(y) == 156
assert np.array_equal(
    pred_mxdna, (p_mxdna >= 0.5).astype(int)
)
assert np.array_equal(
    pred_grover, (p_grover >= 0.5).astype(int)
)

print(f"\nTest samples: {len(y)}")
print(f"Positive samples: {int(y.sum())}")
print(f"Negative samples: {int((y == 0).sum())}")

def calculate_metrics(y, probabilities, predictions):
    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(
            y, predictions, zero_division=0
        ),
        "recall": recall_score(
            y, predictions, zero_division=0
        ),
        "f1": f1_score(
            y, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y, probabilities),
    }

metrics_mxdna = calculate_metrics(
    y, p_mxdna, pred_mxdna
)

metrics_grover = calculate_metrics(
    y, p_grover, pred_grover
)

print("1. TEST METRICS")
comparison = pd.DataFrame({
    "Frozen GROVER": metrics_grover,
    "Frozen GROVER + MxDNA": metrics_mxdna,
})

comparison["Difference"] = (
    comparison["Frozen GROVER + MxDNA"]
    - comparison["Frozen GROVER"]
)

print(comparison.to_string(float_format=lambda x: f"{x:.6f}"))

comparison.to_csv(
    f"{OUTPUT_DIR}/metric_comparison.csv"
)
print("2. MCNEMAR'S EXACT TEST")
grover_correct = pred_grover == y
mxdna_correct = pred_mxdna == y
grover_only_correct = int(
    np.sum(grover_correct & ~mxdna_correct)
)
mxdna_only_correct = int(
    np.sum(mxdna_correct & ~grover_correct)
)
discordant = grover_only_correct + mxdna_only_correct
if discordant:
    mcnemar_p = binomtest(
        mxdna_only_correct,
        discordant,
        p=0.5,
        alternative="two-sided",
    ).pvalue
else:
    mcnemar_p = 1.0

print(f"GROVER correct, MxDNA wrong: {grover_only_correct}")
print(f"MxDNA correct, GROVER wrong: {mxdna_only_correct}")
print(f"Discordant samples: {discordant}")
print(f"Exact McNemar p-value: {mcnemar_p:.6f}")
def compute_midrank(x):
    order = np.argsort(x)
    sorted_x = x[order]

    n = len(x)
    midranks = np.zeros(n, dtype=float)

    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1

        midranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j

    result = np.empty(n, dtype=float)
    result[order] = midranks
    return result

def fast_delong(predictions_sorted, positive_count):
    """
    DeLong covariance for correlated ROC-AUC estimates.

    Positive samples must appear before negative samples.
    """
    m = positive_count
    n = predictions_sorted.shape[1] - m
    k = predictions_sorted.shape[0]

    positive = predictions_sorted[:, :m]
    negative = predictions_sorted[:, m:]

    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))

    for r in range(k):
        tx[r] = compute_midrank(positive[r])
        ty[r] = compute_midrank(negative[r])
        tz[r] = compute_midrank(predictions_sorted[r])

    aucs = (
        tz[:, :m].sum(axis=1) / (m * n)
        - (m + 1) / (2 * n)
    )

    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m

    sx = np.cov(v01)
    sy = np.cov(v10)

    covariance = sx / m + sy / n
    return aucs, covariance

print("3. DELONG TEST: ROC-AUC DIFFERENCE")
order = np.argsort(-y)

predictions_sorted = np.vstack([
    p_mxdna[order],
    p_grover[order],
])

aucs, covariance = fast_delong(
    predictions_sorted,
    int(y.sum()),
)

auc_difference = aucs[0] - aucs[1]

contrast = np.array([1.0, -1.0])
variance = contrast @ covariance @ contrast.T

if variance > 0:
    z_score = auc_difference / np.sqrt(variance)
    delong_p = 2 * norm.sf(abs(z_score))
else:
    z_score = 0.0
    delong_p = 1.0

print(f"GROVER AUC:       {aucs[1]:.6f}")
print(f"GROVER + MxDNA:   {aucs[0]:.6f}")
print(f"AUC difference:   {auc_difference:+.6f}")
print(f"DeLong z-score:    {z_score:.6f}")
print(f"DeLong p-value:    {delong_p:.6f}")

print("4. PAIRED STRATIFIED BOOTSTRAP")
rng = np.random.default_rng(SEED)

positive_indices = np.where(y == 1)[0]
negative_indices = np.where(y == 0)[0]

metric_names = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
]

bootstrap_differences = {
    name: [] for name in metric_names
}

for iteration in range(N_BOOTSTRAP):

    # Resample positives and negatives separately.
    # Both models use exactly the same sampled indices.
    sampled_positive = rng.choice(
        positive_indices,
        size=len(positive_indices),
        replace=True,
    )

    sampled_negative = rng.choice(
        negative_indices,
        size=len(negative_indices),
        replace=True,
    )

    indices = np.concatenate([
        sampled_positive,
        sampled_negative,
    ])

    y_b = y[indices]

    mxdna_b = calculate_metrics(
        y_b,
        p_mxdna[indices],
        pred_mxdna[indices],
    )

    grover_b = calculate_metrics(
        y_b,
        p_grover[indices],
        pred_grover[indices],
    )

    for name in metric_names:
        bootstrap_differences[name].append(
            mxdna_b[name] - grover_b[name]
        )

bootstrap_results = []

for name in metric_names:
    values = np.asarray(bootstrap_differences[name])

    lower, upper = np.percentile(
        values, [2.5, 97.5]
    )

    observed = metrics_mxdna[name] - metrics_grover[name]

    bootstrap_results.append({
        "metric": name,
        "observed_difference": observed,
        "ci_2.5%": lower,
        "ci_97.5%": upper,
        "bootstrap_probability_positive": np.mean(values > 0),
    })

    print(
        f"{name:12s} "
        f"difference={observed:+.6f} "
        f"95% CI=[{lower:+.6f}, {upper:+.6f}] "
        f"P(diff > 0)={np.mean(values > 0):.4f}"
    )

bootstrap_df = pd.DataFrame(bootstrap_results)

bootstrap_df.to_csv(
    f"{OUTPUT_DIR}/paired_bootstrap_results.csv",
    index=False,
)

print("5. PROBABILITY CHANGE ANALYSIS")
probability_difference = p_mxdna - p_grover

print(
    "Mean absolute probability change:",
    f"{np.mean(np.abs(probability_difference)):.8f}",
)

print(
    "Median absolute probability change:",
    f"{np.median(np.abs(probability_difference)):.8f}",
)

print(
    "Maximum absolute probability change:",
    f"{np.max(np.abs(probability_difference)):.8f}",
)

print(
    "Probabilities increased:",
    int(np.sum(probability_difference > 0)),
)

print(
    "Probabilities decreased:",
    int(np.sum(probability_difference < 0)),
)

print(
    "Unchanged probabilities:",
    int(np.sum(probability_difference == 0)),
)

print("6. CLASSIFICATION CHANGES")
changed = pred_mxdna != pred_grover

print(f"Changed classifications: {int(changed.sum())}")

if changed.any():
    changed_df = df.loc[changed, [
        "chrom",
        "start",
        "label",
        "motif",
        "repeat_copies",
        "zero_gate_probability",
        "learned_gate_probability",
        "zero_gate_prediction",
        "learned_gate_prediction",
    ]].copy()

    changed_df["grover_correct"] = (
        changed_df["zero_gate_prediction"]
        == changed_df["label"]
    )

    changed_df["mxdna_correct"] = (
        changed_df["learned_gate_prediction"]
        == changed_df["label"]
    )

    print("\nChanged samples:")
    print(changed_df.to_string(index=False))

    changed_df.to_csv(
        f"{OUTPUT_DIR}/changed_classifications.csv",
        index=False,
    )
else:
    print("No classification changes.")

print("7. ERROR SUMMARY")
print(
    f"Frozen GROVER errors: "
    f"{int(np.sum(pred_grover != y))}"
)

print(
    f"GROVER + MxDNA errors: "
    f"{int(np.sum(pred_mxdna != y))}"
)

print(
    f"Errors corrected by MxDNA: {mxdna_only_correct}"
)

print(
    f"New errors introduced by MxDNA: {grover_only_correct}"
)
summary = pd.DataFrame([{
    "n": len(y),
    "grover_auc": metrics_grover["roc_auc"],
    "mxdna_auc": metrics_mxdna["roc_auc"],
    "auc_difference": auc_difference,
    "delong_p": delong_p,
    "mcnemar_p": mcnemar_p,
    "grover_only_correct": grover_only_correct,
    "mxdna_only_correct": mxdna_only_correct,
    "grover_errors": int(np.sum(pred_grover != y)),
    "mxdna_errors": int(np.sum(pred_mxdna != y)),
}])

summary.to_csv(
    f"{OUTPUT_DIR}/statistical_summary.csv",
    index=False,
)

print("ANALYSIS COMPLETE")
print(f"Results saved to: {OUTPUT_DIR}")
