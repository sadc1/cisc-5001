from transformers import AutoTokenizer
from collections import Counter

MODEL_PATH = "./grover/model"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
sequences = [
    ("Repeat", "ATG" * 8),
    ("Repeat", "CAG" * 8),
    ("Repeat", "AC" * 12),
    ("Repeat", "GATA" * 6),

    ("Control", "GAGTAGTATTGGATGAAGATGTTA"),
    ("Control", "GGGGCAGACCCAAAACAGCCGGCA"),
    ("Control", "CCAAACACCACACAACAACCCAAC"),
    ("Control", "TGATAAATAAAGAGGTGTAAGATA"),
]
print("\nGROVER TOKENIZATION FEATURES\n")
for label, sequence in sequences:
    tokens = tokenizer.tokenize(sequence)
    token_count = len(tokens)
    average_length = sum(
        len(token) for token in tokens
    ) / token_count
    unique_count = len(set(tokens))
    repeated_pairs = sum(
        tokens[i] == tokens[i + 1]
        for i in range(len(tokens) - 1)
    )
    pair_count = max(token_count - 1, 1)
    repeated_fraction = repeated_pairs / pair_count
    print(f"Class: {label}")
    print(f"Sequence: {sequence}")
    print(f"Token count: {token_count}")
    print(f"Average token length: {average_length:.2f}")
    print(f"Unique tokens: {unique_count}")
    print(f"Repeated-token fraction: {repeated_fraction:.2f}")
