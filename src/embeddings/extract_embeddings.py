import torch
import numpy as np

from transformers import AutoTokenizer, AutoModelForMaskedLM

MODEL_PATH = "./grover/model"
print("Loading GROVER tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Loading GROVER model...")
model = AutoModelForMaskedLM.from_pretrained(MODEL_PATH)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = model.to(device)
model.eval()

print("Device:", device)
sequence = "ATGATGATGATGATGATGATG"

inputs = tokenizer(
    sequence,
    return_tensors="pt",
    truncation=True,
    max_length=512
)

inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}

print("\nDNA sequence:", sequence)

print(
    "Tokens:",
    tokenizer.convert_ids_to_tokens(
        inputs["input_ids"][0]
    )
)
with torch.inference_mode():
    outputs = model(
        **inputs,
        output_hidden_states=True,
        return_dict=True
    )

    # Final transformer layer
    last_hidden_state = outputs.hidden_states[-1]

    # Extract CLS token representation
    cls_embedding = last_hidden_state[:, 0, :]
embedding = cls_embedding.cpu().numpy()
print("\nEmbedding shape:", embedding.shape)
print("\nFirst 10 embedding values:")
print(embedding[0][:10])
np.save(
    "grover_embedding.npy",
    embedding
)
print("\nEmbedding saved successfully!")
