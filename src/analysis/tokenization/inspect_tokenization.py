
from transformers import AutoTokenizer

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
    ("Control", "TGATAAATAAAGAGGTGTAAGATA")
]
print("\nGROVER TOKENIZATION COMPARISON\n")
for label, sequence in sequences:
    tokens = tokenizer.tokenize(sequence)
    print(f"Class: {label}")
    print(f"Sequence: {sequence}")
    print(f"Nucleotide length: {len(sequence)}")
    print(f"Token count: {len(tokens)}")
    print(f"Tokens: {tokens}")
