import pandas as pd
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests

INPUT = "results/finetuned_grover/structure_correlation_data.csv"

df = pd.read_csv(INPUT)

features = [
    "longest_repeated_substring",
    "longest_tandem_tract",
    "period_2_matches",
    "period_3_matches",
    "period_4_matches",
    "period_5_matches",
    "period_6_matches"
]
target = "shuffled_probability"
print("\nWITHIN-MOTIF CORRELATIONS")
results = []
for feature in features:

    x_residual = (
        df[feature]
        - df.groupby("motif")[feature].transform("mean")
    )

    y_residual = (
        df[target]
        - df.groupby("motif")[target].transform("mean")
    )

    pearson_r, pearson_p = pearsonr(
        x_residual,
        y_residual
    )

    # Rank within each motif before pooling.
    x_rank = df.groupby("motif")[feature].rank()
    y_rank = df.groupby("motif")[target].rank()

    spearman_r, spearman_p = pearsonr(
        x_rank,
        y_rank
    )

    results.append({
        "feature": feature,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "spearman_r": spearman_r,
        "spearman_p": spearman_p
    })

results = pd.DataFrame(results)

# Correct for testing seven structural features.
results["spearman_fdr"] = multipletests(
    results["spearman_p"],
    method="fdr_bh"
)[1]

print(results.round(5).to_string(index=False))

print("\nMOTIF-SPECIFIC DIRECTION CONSISTENCY")
for feature in features:
    correlations = []
    for motif, group in df.groupby("motif"):
        if group[feature].nunique() < 2:
            continue
        r, p = spearmanr(
            group[feature],
            group[target]
        )
        correlations.append(r)
    correlations = pd.Series(correlations)
    print(f"\n{feature}")
    print("Motifs analyzed:", len(correlations))
    print("Positive correlations:", (correlations > 0).sum())
    print("Negative correlations:", (correlations < 0).sum())
    print("Mean correlation:", round(correlations.mean(), 4))
    print("Median correlation:", round(correlations.median(), 4))
