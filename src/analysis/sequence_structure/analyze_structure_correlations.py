import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr

INPUT = "results/finetuned_grover/dinucleotide_shuffling_all.csv"
df = pd.read_csv(INPUT)

def longest_repeated_substring(seq):
    n = len(seq)
    best = 0
    for length in range(1, n // 2 + 1):
        seen = set()
        for i in range(n - length + 1):
            sub = seq[i:i + length]
            if sub in seen:
                best = max(best, length)
            else:
                seen.add(sub)
    return best

def longest_tandem_tract(seq):
    n = len(seq)
    best = 0
    for period in range(1, n // 2 + 1):
        for start in range(n - 2 * period + 1):
            length = period
            while (
                start + length + period <= n
                and seq[start + length:start + length + period]
                == seq[start:start + period]
            ):
                length += period

            best = max(best, length)
    return best

def extract_features(seq):
    result = {
        "longest_repeated_substring":
            longest_repeated_substring(seq),

        "longest_tandem_tract":
            longest_tandem_tract(seq)
    }
    for period in range(2, 7):
        matches = 0
        for i in range(len(seq) - 2 * period + 1):
            if (
                seq[i:i + period]
                == seq[i + period:i + 2 * period]
            ):
                matches += 1
        result[f"period_{period}_matches"] = matches
    return result

print("Calculating structural features")
feature_rows = [
    extract_features(seq)
    for seq in df["shuffled_repeat"]
]
features = pd.DataFrame(feature_rows)
df = pd.concat(
    [df.reset_index(drop=True), features],
    axis=1
)
feature_names = list(features.columns)
def correlation_report(data, title):
    print(title)
    print("Sequences:", len(data))
    for feature in feature_names:
        x = data[feature]
        y = data["shuffled_probability"]
        if x.nunique() < 2 or y.nunique() < 2:
            continue
        pearson_r, pearson_p = pearsonr(x, y)
        spearman_r, spearman_p = spearmanr(x, y)
        print(f"\n{feature}")
        print(f"  Pearson r:  {pearson_r:.4f} (p={pearson_p:.5g})")
        print(f"  Spearman r: {spearman_r:.4f} (p={spearman_p:.5g})")

correlation_report(
    df,
    "ALL 17 MOTIFS COMBINED"
)

# Each motif independently
for motif in sorted(df["motif"].unique()):
    subset = df[df["motif"] == motif]

    correlation_report(
        subset,
        f"MOTIF: {motif}"
    )

output = "results/finetuned_grover/structure_correlation_data.csv"
df.to_csv(output, index=False)
print("\nSaved:", output)
