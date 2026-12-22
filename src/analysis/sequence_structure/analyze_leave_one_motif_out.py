
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

INPUT = "results/finetuned_grover/structure_correlation_data.csv"

FEATURE = "period_5_matches"
TARGET = "shuffled_probability"
GROUP = "motif"

OUTPUT = "results/finetuned_grover/leave_one_motif_out.csv"
df = pd.read_csv(INPUT)
df = df.dropna(subset=[FEATURE, TARGET, GROUP]).copy()

motifs = sorted(df[GROUP].unique())

print("\nLEAVE-ONE-MOTIF-OUT ANALYSIS")
print(f"Sequences: {len(df)}")
print(f"Original motifs: {len(motifs)}")
print(f"Feature: {FEATURE}")
print(f"Target: {TARGET}")

def within_motif_correlation(data):
    x_all = []
    y_all = []
    for motif, group in data.groupby(GROUP):
        if group[FEATURE].nunique() < 2:
            continue
        if group[TARGET].nunique() < 2:
            continue
        # Rank separately within each motif.
        x = group[FEATURE].rank().to_numpy()
        y = group[TARGET].rank().to_numpy()
        x_all.extend(x)
        y_all.extend(y)
    if len(x_all) < 3:
        return np.nan
    if np.std(x_all) == 0 or np.std(y_all) == 0:
        return np.nan
    return np.corrcoef(x_all, y_all)[0, 1]

full_rho = within_motif_correlation(df)
print(f"\nFull dataset correlation: {full_rho:.5f}")

results = []
for motif in motifs:
    reduced = df[df[GROUP] != motif].copy()
    rho = within_motif_correlation(reduced)
    results.append({
        "excluded_motif": motif,
        "remaining_motifs": reduced[GROUP].nunique(),
        "spearman_rho": rho,
        "change_from_full": rho - full_rho
    })

results = pd.DataFrame(results)
print("\nLEAVE-ONE-MOTIF-OUT RESULTS")
print(results.round(5).to_string(index=False))
valid = results["spearman_rho"].dropna()

print("\nSENSITIVITY SUMMARY")
print(f"Full correlation:       {full_rho:.5f}")
print(f"Minimum correlation:    {valid.min():.5f}")
print(f"Maximum correlation:    {valid.max():.5f}")
print(f"Mean correlation:       {valid.mean():.5f}")
print(f"Median correlation:     {valid.median():.5f}")

print(
    f"Negative correlations:  "
    f"{(valid < 0).sum()} / {len(valid)}"
)
print(
    f"Positive correlations:  "
    f"{(valid > 0).sum()} / {len(valid)}"
)

if (valid < 0).all():
    print("\nRESULT: Correlation remains negative after excluding every motif.")
elif (valid > 0).all():
    print("\nRESULT: Correlation remains positive after excluding every motif.")
else:
    print("\nRESULT: Correlation changes direction when certain motifs are excluded.")

results["absolute_change"] = results["change_from_full"].abs()
print("\nMOST INFLUENTIAL MOTIFS")
print(
    results.sort_values(
        "absolute_change",
        ascending=False
    ).head(5).round(5).to_string(index=False)
)

results.to_csv(OUTPUT, index=False)
print(f"\nSaved results to: {OUTPUT}")
