import pandas as pd
import numpy as np

INPUT = "results/finetuned_grover/dinucleotide_shuffling_all.csv"
def longest_repeated_substring(seq):
    """Longest substring appearing at least twice, allowing overlap."""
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
    """Longest tract consisting of two or more consecutive motif copies."""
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

def tandem_period_features(seq):
    """Count exact adjacent motif matches for periods 2 through 6."""
    result = {}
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

def extract_features(seq):
    result = {
        "longest_repeated_substring":
            longest_repeated_substring(seq),

        "longest_tandem_tract":
            longest_tandem_tract(seq),
    }
    result.update(tandem_period_features(seq))
    return result

df = pd.read_csv(INPUT)
for motif in ["GTATGTGTGA", "TATGTCTGTG"]:
    group = df[df["motif"] == motif].copy()
    group["predicted_class"] = (
        group["shuffled_probability"] >= 0.5
    )
    print("\nMOTIF:", motif)
    original = group.iloc[0]["original_repeat"]
    print("\nORIGINAL")
    print(pd.Series(extract_features(original)).to_string())
    for prediction, label in [
        (True, "SHUFFLED POSITIVE"),
        (False, "SHUFFLED NEGATIVE")
    ]:
        subset = group[group["predicted_class"] == prediction]
        features = pd.DataFrame([
            extract_features(seq)
            for seq in subset["shuffled_repeat"]
        ])
        print(f"\n{label} (n={len(subset)})")
        print(features.mean().round(3).to_string())
        print("\nMEDIANS")
        print(features.median().round(3).to_string())
