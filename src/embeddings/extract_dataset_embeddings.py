import os
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForMaskedLM

MODEL_PATH = "./grover/model"
DATA_DIR = "data/splits"
OUTPUT_DIR = "data/embeddings"
SPLITS = ["train", "validation", "test"]
BATCH_SIZE = 32
MAX_LENGTH = 512
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
print("Device:", device)
print("\nLoading GROVER tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
print("Loading GROVER model...")
model = AutoModelForMaskedLM.from_pretrained(MODEL_PATH)
model = model.to(device)
model.eval()
# Freeze all pretrained parameters.
for parameter in model.parameters():
    parameter.requires_grad = False
print("GROVER loaded successfully.")
print("Hidden size:", model.config.hidden_size)
for pooling in ["cls", "mean", "metadata"]:
    os.makedirs(
        os.path.join(OUTPUT_DIR, pooling),
        exist_ok=True
    )
# Create dataset splits
for split in SPLITS:
    print(f"PROCESSING: {split.upper()}")
    input_file = os.path.join(
        DATA_DIR,
        f"{split}.csv"
    )
    df = pd.read_csv(input_file)
    sequences = df["sequence"].astype(str).tolist()
    labels = df["label"].to_numpy(dtype=np.int64)
    print("Sequences:", len(sequences))
    cls_embeddings = []
    mean_embeddings = []
    for start in range(0, len(sequences), BATCH_SIZE):
        batch_sequences = sequences[
            start:start + BATCH_SIZE
        ]
        # Tokenize DNA sequences.
        encoded = tokenizer(
            batch_sequences,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_special_tokens_mask=True
        )
        # Keep special-token information for pooling.
        special_mask = encoded.pop(
            "special_tokens_mask"
        ).to(device)
        # Move model inputs to GPU or CPU.
        model_inputs = {
            key: value.to(device)
            for key, value in encoded.items()
        }
        with torch.inference_mode():
            outputs = model(
                **model_inputs,
                output_hidden_states=True,
                return_dict=True
            )
            # Final transformer layer.
            hidden = outputs.hidden_states[-1]
            cls = hidden[:, 0, :]
            # Mean pooling
            # Exclude padding and special tokens.
            valid_mask = (
                model_inputs["attention_mask"].bool()
                & ~special_mask.bool()
            )
            valid_mask = valid_mask.unsqueeze(-1)
            masked_hidden = (
                hidden * valid_mask
            )
            token_counts = valid_mask.sum(dim=1)
            if torch.any(token_counts == 0):
                raise ValueError(
                    "A sequence has no DNA tokens after masking."
                )
            mean = (
                masked_hidden.sum(dim=1)
                / token_counts
            )
        cls_embeddings.append(
            cls.cpu().numpy()
        )
        mean_embeddings.append(
            mean.cpu().numpy()
        )
        completed = min(
            start + BATCH_SIZE,
            len(sequences)
        )
        print(
            f"Processed {completed}/{len(sequences)} sequences"
        )
    cls_embeddings = np.concatenate(
        cls_embeddings,
        axis=0
    )
    mean_embeddings = np.concatenate(
        mean_embeddings,
        axis=0
    )
    np.save(
        os.path.join(
            OUTPUT_DIR,
            "cls",
            f"{split}.npy"
        ),
        cls_embeddings
    )
    np.save(
        os.path.join(
            OUTPUT_DIR,
            "mean",
            f"{split}.npy"
        ),
        mean_embeddings
    )
    np.save(
        os.path.join(
            OUTPUT_DIR,
            "metadata",
            f"{split}_labels.npy"
        ),
        labels
    )
    df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "metadata",
            f"{split}.csv"
        ),
        index=False
    )
    print("\nEXTRACTION RESULTS")
    print("CLS embedding shape:", cls_embeddings.shape)
    print("Mean embedding shape:", mean_embeddings.shape)
    print("Labels shape:", labels.shape)
    print(
        "CLS embeddings finite:",
        np.isfinite(cls_embeddings).all()
    )
    print(
        "Mean embeddings finite:",
        np.isfinite(mean_embeddings).all()
    )
    assert np.isfinite(cls_embeddings).all()
    assert np.isfinite(mean_embeddings).all()
    assert cls_embeddings.shape == (
        len(df),
        model.config.hidden_size
    )
    assert mean_embeddings.shape == (
        len(df),
        model.config.hidden_size
    )
print("ALL EMBEDDINGS EXTRACTED SUCCESSFULLY")
print("Output directory:", OUTPUT_DIR)
