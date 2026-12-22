import os
import numpy as np
import pandas as pd
import torch

from collections import defaultdict, Counter
from transformers import AutoTokenizer, AutoModel
from torch import nn
SEED = 42
N_SHUFFLES = 100

MODEL_PATH = "./grover/model"
TOKENIZER_PATH = "results/finetuned_grover/tokenizer"
CHECKPOINT_PATH = "results/finetuned_grover/best_model.pt"

PREDICTIONS_PATH = "results/finetuned_grover/test_predictions.csv"
DATASET_PATH = "data/tandem_repeats.csv"

OUTPUT_DIR = "results/finetuned_grover"

MAX_LENGTH = 512

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

rng = np.random.default_rng(SEED)

os.makedirs(OUTPUT_DIR, exist_ok=True)
class GROVERClassifier(nn.Module):
    def __init__(self, model_path):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(
            model_path,
            add_pooling_layer=False
        )

        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden_size, 2)

    def forward(
        self,
        input_ids,
        attention_mask,
        special_tokens_mask
    ):

        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden = outputs.last_hidden_state

        valid_mask = (
            attention_mask.bool()
            & ~special_tokens_mask.bool()
        )

        valid_mask = valid_mask.unsqueeze(-1)

        hidden = hidden * valid_mask

        summed = hidden.sum(dim=1)

        counts = valid_mask.sum(dim=1).clamp(min=1)

        pooled = summed / counts

        pooled = self.dropout(pooled)

        logits = self.classifier(pooled)

        return logits
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    TOKENIZER_PATH
)
print("Loading model...")
model = GROVERClassifier(MODEL_PATH)
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)
if isinstance(checkpoint, dict):
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
else:
    state_dict = checkpoint

# Handle DataParallel checkpoints.
if any(key.startswith("module.") for key in state_dict):
    state_dict = {
        key.replace("module.", "", 1): value
        for key, value in state_dict.items()
    }

model.load_state_dict(state_dict)
model.to(DEVICE)
model.eval()
print(f"Model loaded on {DEVICE}")

def dinucleotide_counts(sequence):
    return Counter(
        sequence[i:i + 2]
        for i in range(len(sequence) - 1)
    )

def dinucleotide_shuffle(sequence, rng):
    """
    Randomize a DNA sequence while preserving:

    - Sequence length
    - First nucleotide
    - Last nucleotide
    - Exact dinucleotide counts

    Uses randomized Eulerian traversal of the
    directed dinucleotide graph.
    """

    if len(sequence) < 3:
        return sequence
    graph = defaultdict(list)
    # Each adjacent nucleotide pair is a directed edge.
    for a, b in zip(sequence[:-1], sequence[1:]):
        graph[a].append(b)

    # Randomize outgoing edge order.
    for base in graph:
        rng.shuffle(graph[base])

    # Hierholzer's algorithm.
    stack = [sequence[0]]
    path = []
    while stack:
        current = stack[-1]
        if graph[current]:
            next_base = graph[current].pop()
            stack.append(next_base)
        else:
            path.append(stack.pop())
    shuffled = "".join(reversed(path))
    # Validate the shuffle.
    assert len(shuffled) == len(sequence)
    assert shuffled[0] == sequence[0]
    assert shuffled[-1] == sequence[-1]
    assert (
        dinucleotide_counts(shuffled)
        == dinucleotide_counts(sequence)
    )

    return shuffled

torch.no_grad()
def predict(sequence):
    encoded = tokenizer(
        sequence,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
        return_special_tokens_mask=True
    )

    input_ids = encoded["input_ids"].to(DEVICE)

    attention_mask = encoded["attention_mask"].to(DEVICE)

    special_tokens_mask = encoded[
        "special_tokens_mask"
    ].to(DEVICE)

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        special_tokens_mask=special_tokens_mask
    )

    probabilities = torch.softmax(logits, dim=1)

    positive_probability = probabilities[0, 1].item()

    logit_margin = (
        logits[0, 1] - logits[0, 0]
    ).item()
    return positive_probability, logit_margin
print("\nLoading test predictions...")
predictions = pd.read_csv(PREDICTIONS_PATH)
dataset = pd.read_csv(DATASET_PATH)
# The prediction file may not contain the DNA sequences  or repeat annotation columns. Merge it  with the dataset using genomic window coordinates.
if "sequence" not in predictions.columns:
    print("Merging predictions with original dataset...")
    merge_columns = ["chrom", "start", "end"]
    predictions = predictions.merge(
        dataset,
        on=merge_columns,
        how="left",
        suffixes=("", "_dataset")
    )
else:
    # If sequences are present, add any missing annotation fields from the original dataset.
    needed_columns = [
        "repeat_start",
        "repeat_end",
        "repeat_copies",
        "motif"
    ]
    if any(
        column not in predictions.columns
        for column in needed_columns
    ):
        merge_columns = ["chrom", "start", "end"]
        annotation_columns = merge_columns + [
            column
            for column in needed_columns
            if column not in predictions.columns
        ]
        predictions = predictions.merge(
            dataset[annotation_columns],
            on=merge_columns,
            how="left",
            suffixes=("", "_dataset")
        )
# Normalize label column names.
column_aliases = {
    "true_label": [
        "true_label",
        "label",
        "true"
    ],
    "predicted_label": [
        "predicted_label",
        "pred_label",
        "prediction",
        "pred"
    ],
    "chrom": [
        "chrom",
        "chromosome"
    ]
}
for canonical, aliases in column_aliases.items():
    if canonical not in predictions.columns:
        for alias in aliases:
            if alias in predictions.columns:
                predictions[canonical] = predictions[alias]
                break

required_columns = [
    "sequence",
    "true_label",
    "predicted_label",
    "chrom",
    "start",
    "end",
    "repeat_start",
    "repeat_end",
    "repeat_copies",
    "motif"
]

missing = [
    column
    for column in required_columns
    if column not in predictions.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}\n"
        f"Available columns: {list(predictions.columns)}"
    )

# Keep positive test sequences with 2-5 repeat copies.
low_copy = predictions[
    (predictions["true_label"] == 1)
    & (predictions["repeat_copies"] >= 2)
    & (predictions["repeat_copies"] <= 5)
].copy()
low_copy.reset_index(drop=True, inplace=True)

low_copy["repeat_start_rel"] = (
    low_copy["repeat_start"] - low_copy["start"]
)

low_copy["repeat_end_rel"] = (
    low_copy["repeat_end"] - low_copy["start"]
)

print(
    f"Low-copy positive test sequences: {len(low_copy)}"
)

print(f"Shuffles per sequence: {N_SHUFFLES}")


if len(low_copy) == 0:
    raise ValueError(
        "No low-copy positive test sequences found."
    )

for index, row in low_copy.iterrows():
    sequence = str(row["sequence"])
    repeat_start = int(row["repeat_start_rel"])
    repeat_end = int(row["repeat_end_rel"])
    if not (
        0 <= repeat_start < repeat_end <= len(sequence)
    ):
        raise ValueError(
            f"Invalid repeat coordinates for row {index}: "
            f"{repeat_start}-{repeat_end}, "
            f"sequence length={len(sequence)}. "
            f"Original genomic coordinates: "
            f"{row['repeat_start']}-{row['repeat_end']}; "
            f"window coordinates: {row['start']}-{row['end']}"
        )
all_results = []
sequence_results = []
print("\nStarting dinucleotide-preserving shuffling...")
for index, row in low_copy.iterrows():
    sequence = str(row["sequence"])
    repeat_start = int(row["repeat_start_rel"])
    repeat_end = int(row["repeat_end_rel"])

    repeat = sequence[repeat_start:repeat_end]

    motif = row["motif"]
    chromosome = row["chrom"]

    true_label = int(row["true_label"])
    predicted_label = int(row["predicted_label"])

    correct = predicted_label == true_label

    # Original prediction.
    original_probability, original_margin = predict(
        sequence
    )

    shuffled_probabilities = []
    shuffled_margins = []

    sequence_shuffle_results = []

    for shuffle_number in range(N_SHUFFLES):
        # Shuffle only the annotated repeat.
        shuffled_repeat = dinucleotide_shuffle(
            repeat,
            rng
        )
        # Keep genomic context unchanged.
        modified_sequence = (
            sequence[:repeat_start]
            + shuffled_repeat
            + sequence[repeat_end:]
        )
        # Predict shuffled sequence.
        probability, margin = predict(
            modified_sequence
        )
        shuffled_probabilities.append(probability)
        shuffled_margins.append(margin)
        result = {
            "sequence_index": index,
            "shuffle_number": shuffle_number + 1,

            "chrom": chromosome,
            "motif": motif,
            "repeat_copies": row["repeat_copies"],

            "correct": correct,

            "original_sequence": sequence,
            "original_repeat": repeat,

            "shuffled_repeat": shuffled_repeat,
            "shuffled_sequence": modified_sequence,

            "shuffle_changed_sequence": (
                shuffled_repeat != repeat
            ),

            "original_probability": original_probability,
            "shuffled_probability": probability,

            "original_margin": original_margin,
            "shuffled_margin": margin
        }

        all_results.append(result)
        sequence_shuffle_results.append(result)

    mean_shuffled_probability = np.mean(
        shuffled_probabilities
    )

    median_shuffled_probability = np.median(
        shuffled_probabilities
    )

    mean_shuffled_margin = np.mean(
        shuffled_margins
    )

    median_shuffled_margin = np.median(
        shuffled_margins
    )
    # Positive change means the original sequence had a higher positive probability/margin.
    probability_change = (
        original_probability - mean_shuffled_probability
    )

    margin_change = (
        original_margin - mean_shuffled_margin
    )

    fraction_changed = np.mean([
        result["shuffle_changed_sequence"]
        for result in sequence_shuffle_results
    ])

    sequence_results.append({
        "sequence_index": index,
        "chrom": chromosome,
        "motif": motif,
        "repeat_copies": row["repeat_copies"],
        "correct": correct,
        "original_probability": original_probability,
        "mean_shuffled_probability": (
            mean_shuffled_probability
        ),
        "median_shuffled_probability": (
            median_shuffled_probability
        ),
        "probability_change": probability_change,
        "original_margin": original_margin,
        "mean_shuffled_margin": mean_shuffled_margin,
        "median_shuffled_margin": (
            median_shuffled_margin
        ),
        "margin_change": margin_change,
        "fraction_changed": fraction_changed
    })

    print(f"\nMotif: {motif}")
    print(f"Chromosome: {chromosome}")
    print(f"Repeat: {repeat}")

    print(
        f"Original probability: "
        f"{original_probability:.8f}"
    )

    print(
        f"Mean shuffled probability: "
        f"{mean_shuffled_probability:.8f}"
    )

    print(
        f"Median shuffled probability: "
        f"{median_shuffled_probability:.8f}"
    )

    print(
        f"Probability change: "
        f"{probability_change:.8f}"
    )

    print(
        f"Logit margin change: "
        f"{margin_change:.8f}"
    )
all_results_df = pd.DataFrame(all_results)
sequence_results_df = pd.DataFrame(sequence_results)
all_results_path = os.path.join(
    OUTPUT_DIR,
    "dinucleotide_shuffling_all.csv"
)

summary_path = os.path.join(
    OUTPUT_DIR,
    "dinucleotide_shuffling_summary.csv"
)

all_results_df.to_csv(
    all_results_path,
    index=False
)

sequence_results_df.to_csv(
    summary_path,
    index=False
)
print("\n\nGROUP COMPARISON")
for correct_value, group_name in [
    (False, "FALSE NEGATIVES"),
    (True, "TRUE POSITIVES")
]:

    group = sequence_results_df[
        sequence_results_df["correct"] == correct_value
    ]

    print(
        f"\n{group_name} (n={len(group)})"
    )

    columns = [
        "original_probability",
        "mean_shuffled_probability",
        "probability_change",
        "margin_change"
    ]

    if len(group) > 0:

        print(
            group[columns].describe().round(6)
        )
print("\n\nINDIVIDUAL RESULTS")
display_columns = [
    "motif",
    "correct",
    "original_probability",
    "mean_shuffled_probability",
    "probability_change",
    "margin_change"
]
print(
    sequence_results_df[
        display_columns
    ].to_string(index=False)
)
print("\n\nSHUFFLING VALIDATION")
changed_fraction = all_results_df[
    "shuffle_changed_sequence"
].mean()
print(
    f"Fraction of shuffles that changed the repeat: "
    f"{changed_fraction:.4f}"
)
validation_passed = True

for _, result in all_results_df.iterrows():
    original = result["original_repeat"]
    shuffled = result["shuffled_repeat"]

    if len(original) != len(shuffled):

        validation_passed = False
        break

    if dinucleotide_counts(original) != dinucleotide_counts(shuffled):

        validation_passed = False
        break
print(
    "All shuffled repeats preserve dinucleotide counts:",
    validation_passed
)
print(
    "\nSaved detailed results to:",
    all_results_path
)
print(
    "Saved sequence summaries to:",
    summary_path
)
