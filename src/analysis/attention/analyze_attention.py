
import torch
import pandas as pd
import numpy as np
from transformers import AutoModel, AutoTokenizer
from pathlib import Path

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIR = "results/finetuned_grover"
CHECKPOINT = f"{MODEL_DIR}/best_model.pt"
tokenizer = AutoTokenizer.from_pretrained(
    f"{MODEL_DIR}/tokenizer"
)
encoder = AutoModel.from_pretrained(
    "./grover/model",
    add_pooling_layer=False
)
checkpoint = torch.load(
    CHECKPOINT,
    map_location=DEVICE,
    weights_only=False
)
# The checkpoint contains the complete classifier state.
# Load the encoder weights from the classifier checkpoint.
encoder_state = {
    key.replace("encoder.", "", 1): value
    for key, value in checkpoint["model_state_dict"].items()
    if key.startswith("encoder.")
}
encoder.load_state_dict(encoder_state)
encoder.to(DEVICE)
encoder.eval()
examples = [
    {
        "name": "false_negative_CAGGAGCT",
        "sequence": "CAGGAGCT" * 3,
    },
    {
        "name": "true_positive_CCTTTCC",
        "sequence": "CCTTTCC" * 4,
    },
]
for example in examples:
    encoded = tokenizer(
        example["sequence"],
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=512
    )
    offsets = encoded.pop("offset_mapping")[0].numpy()
    # Exclude padding and special tokens from the attention analysis.
    special_mask = encoded["input_ids"][0].tolist()
    special_tokens = set(tokenizer.all_special_ids)
    valid = np.array([
        token_id not in special_tokens
        for token_id in special_mask
    ])
    inputs = {
        key: value.to(DEVICE)
        for key, value in encoded.items()
    }
    with torch.no_grad():
        outputs = encoder(
            **inputs,
            output_attentions=True,
            return_dict=True
        )

    # Shape: [layers, batch, heads, query_tokens, key_tokens]
    attentions = torch.stack(outputs.attentions).cpu().numpy()[:, 0]
    print(example["name"])
    tokens = tokenizer.convert_ids_to_tokens(
        encoded["input_ids"][0]
    )
    print("\nTokens:")
    for i, (token, offset) in enumerate(zip(tokens, offsets)):
        print(
            f"{i:3d}  {token:15s} "
            f"offset={tuple(offset)}"
        )
    # The synthetic sequence is entirely repeat sequence.
    # Calculate the attention directed to each token.
    token_indices = np.where(valid)[0]
    print("\nAttention directed to each token:")
    print("(Average across query tokens and attention heads)")
    for layer in [0, 5, 9, 10, 11]:
        layer_attention = attentions[layer]
        # Average over heads and query positions.
        # Remaining dimension represents key tokens.
        attention_to_tokens = layer_attention.mean(axis=0).mean(axis=0)
        print(f"\nLayer {layer + 1}:")
        for i in token_indices:
            print(
                f"{tokens[i]:15s} "
                f"offset={tuple(offsets[i])} "
                f"attention={attention_to_tokens[i]:.4f}"
            )
