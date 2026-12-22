import pandas as pd

df = pd.read_csv("data/tandem_repeats.csv")
print("\nDATASET VALIDATION")
print("\nClass distribution:")
print(df["label"].value_counts())

lengths = df["sequence"].str.len()

print("\nSequence lengths:")
print(lengths.value_counts())

invalid = df[
    ~df["sequence"].str.fullmatch("[ACGT]+")
]

print("\nSequences with invalid nucleotides:", len(invalid))
print("\nDuplicate sequences:", df["sequence"].duplicated().sum())
print("\nGC content by class:")
print(df.groupby("label")["gc_fraction"].agg(
    ["mean", "std", "min", "max"]
))

print("\nChromosome distribution by class:")
print(pd.crosstab(df["chrom"], df["label"]))

positive = df[df["label"] == 1]

overlap = (
    (positive["repeat_start"] < positive["end"]) &
    (positive["repeat_end"] > positive["start"])
)

fully_contained = (
    (positive["repeat_start"] >= positive["start"]) &
    (positive["repeat_end"] <= positive["end"])
)

print("\nPositive annotation checks:")
print("Overlapping annotations:", overlap.sum())
print("Fully contained annotations:", fully_contained.sum())
print("Total positive examples:", len(positive))
print("\nVALIDATION COMPLETE")
