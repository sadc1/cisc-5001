import os
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

INPUT_FILE = "data/tandem_repeats.csv"
OUTPUT_DIR = "data/splits"
RANDOM_SEED = 42

df = pd.read_csv(INPUT_FILE)

X = df["sequence"]
y = df["label"]
groups = df["chrom"]

print("LOADED DATASET")
print(f"Total sequences: {len(df)}")
print(f"Chromosomes: {groups.nunique()}")
print()

splitter_1 = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_SEED
)

train_val_idx, test_idx = next(
    splitter_1.split(X, y, groups)
)

train_val = df.iloc[train_val_idx].copy()
test = df.iloc[test_idx].copy()

splitter_2 = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_SEED
)

train_idx, val_idx = next(
    splitter_2.split(
        train_val["sequence"],
        train_val["label"],
        train_val["chrom"]
    )
)

train = train_val.iloc[train_idx].copy()
val = train_val.iloc[val_idx].copy()

train_chroms = set(train["chrom"])
val_chroms = set(val["chrom"])
test_chroms = set(test["chrom"])

assert train_chroms.isdisjoint(val_chroms)
assert train_chroms.isdisjoint(test_chroms)
assert val_chroms.isdisjoint(test_chroms)

# Check that all splits contain both classes.
for name, subset in [
    ("Training", train),
    ("Validation", val),
    ("Test", test)
]:
    assert set(subset["label"]) == {0, 1}, (
        f"{name} split is missing a class!"
    )

os.makedirs(OUTPUT_DIR, exist_ok=True)

train.to_csv(f"{OUTPUT_DIR}/train.csv", index=False)
val.to_csv(f"{OUTPUT_DIR}/validation.csv", index=False)
test.to_csv(f"{OUTPUT_DIR}/test.csv", index=False)

print("DATASET SPLITTING COMPLETE")

for name, subset in [
    ("TRAINING", train),
    ("VALIDATION", val),
    ("TEST", test)
]:
    print(f"\n{name} SET")
    print("-" * 40)
    print(f"Sequences: {len(subset)}")
    print(f"Positive: {(subset['label'] == 1).sum()}")
    print(f"Negative: {(subset['label'] == 0).sum()}")
    print(f"Chromosomes: {sorted(subset['chrom'].unique())}")

print("Training/Validation overlap:", train_chroms & val_chroms)
print("Training/Test overlap:", train_chroms & test_chroms)
print("Validation/Test overlap:", val_chroms & test_chroms)

print("\nFILES SAVED")
print(f"{OUTPUT_DIR}/train.csv")
print(f"{OUTPUT_DIR}/validation.csv")
print(f"{OUTPUT_DIR}/test.csv")
