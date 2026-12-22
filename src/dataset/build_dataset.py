import csv
import random
from bisect import bisect_right
from collections import defaultdict
from pyfaidx import Fasta

BASE_DIR = "data/hg38"

FASTA_PATH = f"{BASE_DIR}/hg38.fa"
BED_PATH = f"{BASE_DIR}/hg38.trf.bed"

OUTPUT_PATH = "data/tandem_repeats.csv"

WINDOW_SIZE = 256
NUM_POSITIVES = 500
NUM_NEGATIVES = 500

SEED = 42
random.seed(SEED)

PRIMARY_CHROMS = {
    *(f"chr{i}" for i in range(1, 23)),
    "chrX",
    "chrY",
}

print("Loading reference genome...")

genome = Fasta(
    FASTA_PATH,
    as_raw=True,
    sequence_always_upper=True
)

chrom_sizes = {
    chrom: len(genome[chrom])
    for chrom in PRIMARY_CHROMS
    if chrom in genome
}

print(f"Loaded {len(chrom_sizes)} primary chromosomes.")

print("Reading TRF annotations...")

annotations = []
intervals = defaultdict(list)

POOL_SIZE = 20000
seen = 0

with open(BED_PATH) as f:
    for line in f:
        fields = line.strip().split()

        if len(fields) < 16:
            continue

        chrom = fields[0]

        if chrom not in chrom_sizes:
            continue

        start = int(fields[1])
        end = int(fields[2])
        motif_length = int(fields[4])
        copies = float(fields[5])
        motif = fields[15]

        if start < 0 or end <= start:
            continue

        record = {
            "chrom": chrom,
            "start": start,
            "end": end,
            "motif": motif,
            "motif_length": motif_length,
            "copies": copies,
        }

        intervals[chrom].append((start, end))

        seen += 1

        if len(annotations) < POOL_SIZE:
            annotations.append(record)
        else:
            j = random.randrange(seen)
            if j < POOL_SIZE:
                annotations[j] = record

print(f"Read {seen:,} TRF annotations.")
print(f"Candidate positive pool: {len(annotations):,}")

print("Merging repeat intervals...")

merged = {}
merged_starts = {}

for chrom, regions in intervals.items():
    regions.sort()

    combined = []

    for start, end in regions:
        if not combined or start > combined[-1][1]:
            combined.append([start, end])
        else:
            combined[-1][1] = max(combined[-1][1], end)

    merged[chrom] = combined
    merged_starts[chrom] = [x[0] for x in combined]


def overlaps_repeat(chrom, start, end):
    """Check whether a window overlaps any annotated repeat."""

    regions = merged.get(chrom, [])
    starts = merged_starts.get(chrom, [])

    i = bisect_right(starts, start) - 1

    if i >= 0 and regions[i][1] > start:
        return True

    i += 1

    if i < len(regions) and regions[i][0] < end:
        return True

    return False

def extract_window(chrom, center):
    """Extract a fixed-length window around a genomic position."""

    chrom_length = chrom_sizes[chrom]

    if chrom_length < WINDOW_SIZE:
        return None

    start = max(0, center - WINDOW_SIZE // 2)
    start = min(start, chrom_length - WINDOW_SIZE)

    end = start + WINDOW_SIZE

    sequence = str(genome[chrom][start:end]).upper()

    if len(sequence) != WINDOW_SIZE:
        return None

    if any(base not in "ACGT" for base in sequence):
        return None

    return start, end, sequence


def gc_fraction(sequence):
    return (sequence.count("G") + sequence.count("C")) / len(sequence)

print("Generating positive examples...")

random.shuffle(annotations)

positive_rows = []
selected_positive = defaultdict(list)

for record in annotations:

    if len(positive_rows) >= NUM_POSITIVES:
        break
    repeat_length = record["end"] - record["start"]
    if repeat_length > WINDOW_SIZE:
        continue
    chrom = record["chrom"]

    center = (record["start"] + record["end"]) // 2

    result = extract_window(chrom, center)

    if result is None:
        continue

    start, end, sequence = result

    # Avoid overlapping positive windows.
    if any(
        start < previous_end and end > previous_start
        for previous_start, previous_end
        in selected_positive[chrom]
    ):
        continue

    selected_positive[chrom].append((start, end))

    positive_rows.append({
        "sequence": sequence,
        "label": 1,
        "chrom": chrom,
        "start": start,
        "end": end,
        "repeat_start": record["start"],
        "repeat_end": record["end"],
        "motif": record["motif"],
        "motif_length": record["motif_length"],
        "repeat_copies": record["copies"],
        "gc_fraction": round(gc_fraction(sequence), 4),
    })

if len(positive_rows) < NUM_POSITIVES:
    raise RuntimeError(
        f"Only generated {len(positive_rows)} positive examples. "
        "Increase POOL_SIZE or investigate the annotations."
    )

print(f"Generated {len(positive_rows)} positive examples.")

print("Generating negative examples...")

negative_rows = []
selected_negative = defaultdict(list)

chrom_list = list(chrom_sizes)
chrom_weights = [chrom_sizes[c] for c in chrom_list]

for positive in positive_rows:

    target_gc = positive["gc_fraction"]
    found = False

    # First try a close GC match, then relax the threshold.
    for tolerance in (0.10, 0.15, 0.20):

        for attempt in range(20000):

            chrom = random.choices(
                chrom_list,
                weights=chrom_weights,
                k=1
            )[0]

            chrom_length = chrom_sizes[chrom]

            start = random.randint(
                0, chrom_length - WINDOW_SIZE
            )

            end = start + WINDOW_SIZE

            if overlaps_repeat(chrom, start, end):
                continue

            if any(
                start < previous_end and end > previous_start
                for previous_start, previous_end
                in selected_negative[chrom]
            ):
                continue

            sequence = str(genome[chrom][start:end]).upper()

            if len(sequence) != WINDOW_SIZE:
                continue

            if any(base not in "ACGT" for base in sequence):
                continue

            gc = gc_fraction(sequence)

            if abs(gc - target_gc) > tolerance:
                continue

            selected_negative[chrom].append((start, end))

            negative_rows.append({
                "sequence": sequence,
                "label": 0,
                "chrom": chrom,
                "start": start,
                "end": end,
                "repeat_start": "",
                "repeat_end": "",
                "motif": "",
                "motif_length": "",
                "repeat_copies": "",
                "gc_fraction": round(gc, 4),
            })

            found = True
            break

        if found:
            break

    if not found:
        raise RuntimeError(
            "Could not find a suitable negative example. "
            "Consider relaxing the GC matching threshold."
        )

print(f"Generated {len(negative_rows)} negative examples.")

rows = positive_rows + negative_rows

random.shuffle(rows)

columns = [
    "sequence",
    "label",
    "chrom",
    "start",
    "end",
    "repeat_start",
    "repeat_end",
    "motif",
    "motif_length",
    "repeat_copies",
    "gc_fraction",
]

with open(OUTPUT_PATH, "w", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=columns)

    writer.writeheader()
    writer.writerows(rows)

print("\nDATASET CREATED SUCCESSFULLY")
print(f"Output: {OUTPUT_PATH}")
print(f"Total sequences: {len(rows)}")
print(f"Positive examples: {len(positive_rows)}")
print(f"Negative examples: {len(negative_rows)}")
print(f"Sequence length: {WINDOW_SIZE}")
print(f"Random seed: {SEED}")
