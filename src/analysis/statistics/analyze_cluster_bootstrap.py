import numpy as np
import pandas as pd
from scipy.stats import spearmanr
INPUT = "results/finetuned_grover/structure_correlation_data.csv"

N_BOOTSTRAPS = 10000
SEED = 42
CONFIDENCE = 0.95

FEATURES = [
    "longest_repeated_substring",
    "longest_tandem_tract",
    "period_2_matches",
    "period_3_matches",
    "period_4_matches",
    "period_5_matches",
    "period_6_matches"
]

TARGET = "shuffled_probability"
GROUP = "motif"
df = pd.read_csv(INPUT)

required = FEATURES + [TARGET, GROUP]
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required).copy()

motifs = sorted(df[GROUP].unique())
n_motifs = len(motifs)

print("\nMOTIF-LEVEL CLUSTER BOOTSTRAP")
print(f"Sequences: {len(df)}")
print(f"Original motifs: {n_motifs}")
print(f"Bootstraps: {N_BOOTSTRAPS}")

# Each motif is treated as one independent cluster.
groups = {
    motif: df[df[GROUP] == motif].copy()
    for motif in motifs
}

rng = np.random.default_rng(SEED)
rank_data = {}

for feature in FEATURES:
    rank_data[feature] = {}

    for motif in motifs:
        group = groups[motif]

        x = group[feature].rank().to_numpy()
        y = group[TARGET].rank().to_numpy()

        rank_data[feature][motif] = (x, y)

def pooled_within_motif_correlation(feature, sampled_motifs):
    x_all = []
    y_all = []

    for motif in sampled_motifs:
        x, y = rank_data[feature][motif]
        x_all.append(x)
        y_all.append(y)

    x_all = np.concatenate(x_all)
    y_all = np.concatenate(y_all)

    if np.std(x_all) == 0 or np.std(y_all) == 0:
        return np.nan

    return np.corrcoef(x_all, y_all)[0, 1]


# Individual motif-level Spearman correlations.
motif_correlations = {}

for feature in FEATURES:
    motif_correlations[feature] = {}

    for motif in motifs:
        group = groups[motif]

        if group[feature].nunique() < 2:
            continue

        result = spearmanr(
            group[feature],
            group[TARGET]
        )

        if np.isfinite(result.statistic):
            motif_correlations[feature][motif] = result.statistic

results = []
for feature in FEATURES:
    print(f"\nProcessing: {feature}")

    # Original pooled within-motif rank correlation.
    observed = pooled_within_motif_correlation(
        feature, motifs
    )

    # Equal-weight average of motif-specific correlations.
    individual_rhos = np.array(
        list(motif_correlations[feature].values())
    )

    mean_motif_rho = (
        np.mean(individual_rhos)
        if len(individual_rhos) else np.nan
    )

    # Bootstrap distributions.
    bootstrap_pooled = []
    bootstrap_mean_motif = []
    for _ in range(N_BOOTSTRAPS):
        # Sample original motifs, not individual sequences.
        sampled = rng.choice(
            motifs,
            size=n_motifs,
            replace=True
        )

        # Pooled within-motif correlation.
        value = pooled_within_motif_correlation(
            feature, sampled
        )

        if np.isfinite(value):
            bootstrap_pooled.append(value)

        # Equal-weight mean motif-specific correlation.
        sampled_rhos = []

        for motif in sampled:
            if motif in motif_correlations[feature]:
                sampled_rhos.append(
                    motif_correlations[feature][motif]
                )

        if sampled_rhos:
            bootstrap_mean_motif.append(
                np.mean(sampled_rhos)
            )

    bootstrap_pooled = np.array(bootstrap_pooled)
    bootstrap_mean_motif = np.array(bootstrap_mean_motif)

    alpha = 1 - CONFIDENCE

    pooled_low, pooled_high = np.percentile(
        bootstrap_pooled,
        [100 * alpha / 2, 100 * (1 - alpha / 2)]
    )

    mean_low, mean_high = np.percentile(
        bootstrap_mean_motif,
        [100 * alpha / 2, 100 * (1 - alpha / 2)]
    )

    results.append({
        "feature": feature,
        "pooled_rho": observed,
        "pooled_CI_low": pooled_low,
        "pooled_CI_high": pooled_high,
        "bootstrap_fraction_negative": np.mean(
            bootstrap_pooled < 0
        ),
        "mean_motif_rho": mean_motif_rho,
        "mean_motif_CI_low": mean_low,
        "mean_motif_CI_high": mean_high,
        "motifs_with_variation": len(individual_rhos)
    })
results = pd.DataFrame(results)
print("\n\nBOOTSTRAP RESULTS")
print(results.round(4).to_string(index=False))

OUTPUT = "results/finetuned_grover/cluster_bootstrap_results.csv"

results.to_csv(OUTPUT, index=False)

print(f"\nSaved results to: {OUTPUT}")

print("\nINTERPRETATION GUIDE")
print("1. Examine the 95% confidence intervals.")
print("2. If an interval excludes zero, the association")
print("   is more consistent with a positive or negative direction.")
print("3. bootstrap_fraction_negative measures how often")
print("   the pooled association was negative.")
print("4. mean_motif_rho gives each original motif equal weight.")
print("5. These estimates describe the 17 tested motifs;")
print("   they do not establish generalization to all repeats.")
