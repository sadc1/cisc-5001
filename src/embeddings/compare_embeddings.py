
import torch
import numpy as np
import random

from transformers import AutoTokenizer, AutoModelForMaskedLM

MODEL_PATH = "./grover/model"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForMaskedLM.from_pretrained(MODEL_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()
repeats = [
    "ATG" * 8,
    "CAG" * 8,
    "AC" * 12,
    "GATA" * 6
]
controls = []
for i, sequence in enumerate(repeats):
    bases = list(sequence)
    random.Random(i).shuffle(bases)
    controls.append("".join(bases))

sequences = repeats + controls
labels = (
    ["Repeat"] * len(repeats)
    + ["Control"] * len(controls)
)
cls_embeddings = []
mean_embeddings = []
for sequence in sequences:
    inputs = tokenizer(
        sequence,
        return_tensors="pt",
        return_special_tokens_mask=True,
        truncation=True,
        max_length=512
    )
    special_mask = inputs.pop("special_tokens_mask")
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }
    special_mask = special_mask.to(device)
    with torch.inference_mode():

        outputs = model(
            **inputs,
            output_hidden_states=True
        )
        hidden = outputs.hidden_states[-1]
        # CLS pooling
        cls = hidden[:, 0, :]
        # Mean pooling, excluding special tokens
        valid_mask = (
            inputs["attention_mask"]
            * (1 - special_mask)
        )
        mask = valid_mask.unsqueeze(-1)
        mean = (
            (hidden * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )
    cls_embeddings.append(cls.cpu().numpy()[0])
    mean_embeddings.append(mean.cpu().numpy()[0])

cls_embeddings = np.array(cls_embeddings)
mean_embeddings = np.array(mean_embeddings)
np.save("cls_embeddings.npy", cls_embeddings)
np.save("mean_embeddings.npy", mean_embeddings)
print("\nResults:")
for i, sequence in enumerate(sequences):
    print(
        f"{labels[i]:8} | "
        f"{sequence} | "
        f"CLS norm: {np.linalg.norm(cls_embeddings[i]):.3f} | "
        f"Mean norm: {np.linalg.norm(mean_embeddings[i]):.3f}"
    )
print("\nEmbedding comparison complete!")
