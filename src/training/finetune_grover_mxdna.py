import os
import sys
import random
import importlib.util

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModel,
    get_linear_schedule_with_warmup
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from safetensors.torch import load_file

GROVER_PATH = "./grover/model"
GROVER_CHECKPOINT = "results/finetuned_grover/best_model.pt"
TOKENIZER_PATH = "results/finetuned_grover/tokenizer"

MXDNA_PATH = "MxDNA-full/ckpt"

TRAIN_PATH = "data/splits/train.csv"
VAL_PATH = "data/splits/validation.csv"

OUTPUT_DIR = "results/finetuned_grover_mxdna"

MAX_LENGTH = 512
BATCH_SIZE = 16
EPOCHS = 10

LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

PATIENCE = 3
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 70)
print("LOADING MXDNA PACKAGE")
print("=" * 70)

spec = importlib.util.spec_from_file_location(
    "mxdna",
    "MxDNA-full/__init__.py",
    submodule_search_locations=["MxDNA-full"]
)

mxdna = importlib.util.module_from_spec(spec)
sys.modules["mxdna"] = mxdna
spec.loader.exec_module(mxdna)

from mxdna.modeling_mxdna import MxDNAConversionLayer
from mxdna.configuration_mxdna import MxDNAConfig
import mxdna.modeling_mxdna as modeling_mxdna

def unpad_input(hidden_states, attention_mask):

    batch_size, seq_len = attention_mask.shape

    indices = torch.nonzero(
        attention_mask.reshape(-1).bool(),
        as_tuple=False
    ).flatten()

    hidden_size = hidden_states.shape[-1]

    hidden_states_unpad = hidden_states.reshape(
        batch_size * seq_len,
        hidden_size
    )[indices]

    lengths = attention_mask.sum(
        dim=-1,
        dtype=torch.int32
    )

    cu_seqlens = torch.zeros(
        batch_size + 1,
        dtype=torch.int32,
        device=attention_mask.device
    )

    cu_seqlens[1:] = torch.cumsum(
        lengths,
        dim=0
    )

    max_seqlen = int(lengths.max().item())

    return (
        hidden_states_unpad,
        indices,
        cu_seqlens,
        max_seqlen
    )


def pad_input(hidden_states, indices, batch_size, seq_len):

    hidden_size = hidden_states.shape[-1]

    output = torch.zeros(
        batch_size * seq_len,
        hidden_size,
        dtype=hidden_states.dtype,
        device=hidden_states.device
    )

    output[indices] = hidden_states

    return output.reshape(
        batch_size,
        seq_len,
        hidden_size
    )


modeling_mxdna.unpad_input = unpad_input
modeling_mxdna.pad_input = pad_input

class SequenceDataset(Dataset):

    def __init__(self, csv_path):

        self.df = pd.read_csv(csv_path)

        self.sequences = self.df["sequence"].tolist()
        self.labels = self.df["label"].astype(int).tolist()

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):

        return {
            "sequence": self.sequences[index],
            "label": self.labels[index]
        }

class GROVERMxDNAClassifier(nn.Module):

    def __init__(
        self,
        grover_path,
        grover_checkpoint,
        mxdna_path
    ):

        super().__init__()

        print("\nLoading GROVER architecture...")

        self.encoder = AutoModel.from_pretrained(
            grover_path,
            add_pooling_layer=False
        )

        hidden_size = self.encoder.config.hidden_size

        assert hidden_size == 768
        print("Loading fine-tuned GROVER checkpoint...")

        checkpoint = torch.load(
            grover_checkpoint,
            map_location="cpu",
            weights_only=False
        )

        encoder_state = {
            key.replace("encoder.", "", 1): value
            for key, value in checkpoint["model_state_dict"].items()
            if key.startswith("encoder.")
        }

        load_result = self.encoder.load_state_dict(
            encoder_state,
            strict=True
        )

        print("GROVER encoder:", load_result)

        self.dropout = nn.Dropout(0.1)

        self.classifier = nn.Linear(
            hidden_size,
            2
        )

        self.classifier.load_state_dict({
            "weight": checkpoint["model_state_dict"][
                "classifier.weight"
            ],
            "bias": checkpoint["model_state_dict"][
                "classifier.bias"
            ]
        })
        
	print("\nLoading MxDNA configuration...")

        self.mxdna_config = MxDNAConfig.from_pretrained(
            mxdna_path
        )

        assert self.mxdna_config.hidden_size == 512

        self.conversion = MxDNAConversionLayer(
            self.mxdna_config,
            layer_idx=self.mxdna_config.conversion_layer_idx
        )

        print("Loading pretrained MxDNA conversion weights...")

        mx_checkpoint = load_file(
            os.path.join(
                mxdna_path,
                "model.safetensors"
            )
        )

        conversion_state = {
            key.replace(
                "model.conversion_layer.",
                "",
                1
            ): value

            for key, value in mx_checkpoint.items()

            if key.startswith("model.conversion_layer.")
        }

        conversion_result = self.conversion.load_state_dict(
            conversion_state,
            strict=True
        )

        print("MxDNA conversion:", conversion_result)

        # Freeze pretrained conversion weights initially.
        for parameter in self.conversion.parameters():
            parameter.requires_grad = False

        self.conversion.eval()

        self.grover_to_mxdna = nn.Linear(
            768,
            512
        )

        self.mxdna_to_grover = nn.Linear(
            512,
            768
        )

	# Mixing weight.
        self.residual_gate = nn.Parameter(
            torch.tensor(0.01)
        )

        print("\nIntegration architecture initialized.")

    def forward(
        self,
        input_ids,
        attention_mask,
        special_tokens_mask
    ):

        batch_size, seq_len = input_ids.shape

        # GROVER embeddings.
        hidden = self.encoder.embeddings(
            input_ids=input_ids
        )

        # Preserve original BERT attention semantics.
        extended_attention_mask = (
            self.encoder.get_extended_attention_mask(
                attention_mask,
                (batch_size, seq_len),
                device=input_ids.device,
                dtype=hidden.dtype
            )
        )

        # GROVER layers 0-3
        for layer_idx in range(4):

            hidden = self.encoder.encoder.layer[layer_idx](
                hidden,
                attention_mask=extended_attention_mask
            )[0]

        # Save original GROVER representation.
        grover_residual = hidden

        # GROVER 768D embeddings conerted to MxDNA 512D representation
        projected = self.grover_to_mxdna(hidden)

        # Pretrained MxDNA conversion layer.
        # Keep conversion layer in evaluation mode because its pretrained weights are frozen.
        self.conversion.eval()

        conversion_result = self.conversion(
            hidden_states=projected,
            attention_mask=attention_mask,
            special_tokens_mask=special_tokens_mask
        )

        converted_hidden = conversion_result[0][0]

        # MXDNA 512D representation back to GROVER 768D representation.
        converted_hidden = self.mxdna_to_grover(
            converted_hidden
        )

        # Apply the mixing weight/
        hidden = (
            grover_residual
            + self.residual_gate * converted_hidden
        )

        # GROVER layers 4-11.
        for layer_idx in range(4, 12):

            hidden = self.encoder.encoder.layer[layer_idx](
                hidden,
                attention_mask=extended_attention_mask
            )[0]

        # Original GROVER mean pooling.
        valid_mask = (
            attention_mask.bool()
            & ~special_tokens_mask.bool()
        )

        valid_mask = valid_mask.unsqueeze(-1)

        hidden = hidden * valid_mask

        summed = hidden.sum(dim=1)

        counts = valid_mask.sum(
            dim=1
        ).clamp(min=1)

        pooled = summed / counts

        pooled = self.dropout(pooled)

        logits = self.classifier(pooled)

        return logits


tokenizer = None
def collate_batch(batch):

    sequences = [
        item["sequence"]
        for item in batch
    ]

    labels = torch.tensor(
        [item["label"] for item in batch],
        dtype=torch.long
    )

    encoded = tokenizer(
        sequences,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
        return_special_tokens_mask=True
    )

    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "special_tokens_mask": encoded["special_tokens_mask"],
        "labels": labels
    }

def evaluate(model, loader, criterion):

    model.eval()

    all_labels = []
    all_probabilities = []

    total_loss = 0

    with torch.no_grad():

        for batch in loader:

            input_ids = batch["input_ids"].to(DEVICE)

            attention_mask = batch[
                "attention_mask"
            ].to(DEVICE)

            special_tokens_mask = batch[
                "special_tokens_mask"
            ].to(DEVICE)

            labels = batch["labels"].to(DEVICE)

            logits = model(
                input_ids,
                attention_mask,
                special_tokens_mask
            )

            loss = criterion(
                logits,
                labels
            )

            total_loss += (
                loss.item() * labels.size(0)
            )

            probabilities = torch.softmax(
                logits,
                dim=1
            )[:, 1]

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    all_labels = np.array(all_labels)
    all_probabilities = np.array(all_probabilities)

    predictions = (
        all_probabilities >= 0.5
    ).astype(int)

    metrics = {
        "loss": total_loss / len(loader.dataset),

        "accuracy": accuracy_score(
            all_labels,
            predictions
        ),

        "precision": precision_score(
            all_labels,
            predictions,
            zero_division=0
        ),

        "recall": recall_score(
            all_labels,
            predictions,
            zero_division=0
        ),

        "f1": f1_score(
            all_labels,
            predictions,
            zero_division=0
        ),

        "roc_auc": roc_auc_score(
            all_labels,
            all_probabilities
        )
    }

    return metrics

def main():

    global tokenizer

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    print("GROVER + MXDNA FINE-TUNING")
    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("\nLoading fine-tuned GROVER tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_PATH
    )

    print("\nLoading datasets...")

    train_dataset = SequenceDataset(
        TRAIN_PATH
    )

    val_dataset = SequenceDataset(
        VAL_PATH
    )

    print(
        "Training sequences:",
        len(train_dataset)
    )

    print(
        "Validation sequences:",
        len(val_dataset)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_batch
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch
    )

    print("\nInitializing integrated model...")

    model = GROVERMxDNAClassifier(
        GROVER_PATH,
        GROVER_CHECKPOINT,
        MXDNA_PATH
    ).to(DEVICE)

    print("\nTrainable parameters:")

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    frozen = sum(
        parameter.numel()
        for parameter in model.parameters()
        if not parameter.requires_grad
    )

    print(f"Trainable: {trainable:,}")
    print(f"Frozen:    {frozen:,}")

    print("\nRunning initial forward-pass check...")

    sample = next(iter(train_loader))

    with torch.no_grad():

        sample_logits = model(
            sample["input_ids"].to(DEVICE),
            sample["attention_mask"].to(DEVICE),
            sample["special_tokens_mask"].to(DEVICE)
        )

    print("Sample logits:", sample_logits.shape)
    print("Finite:", torch.isfinite(sample_logits).all().item())

    assert sample_logits.shape == (
        len(sample["labels"]),
        2
    )

    assert torch.isfinite(sample_logits).all()

    del sample_logits
    del sample

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Loss and AdamW optimizer
    criterion = nn.CrossEntropyLoss()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    total_steps = (
        len(train_loader) * EPOCHS
    )

    warmup_steps = int(
        total_steps * WARMUP_RATIO
    )

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    print("\nMODEL CONFIGURATION")
    print("Maximum sequence length:", MAX_LENGTH)
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)
    print("Weight decay:", WEIGHT_DECAY)
    print("Warmup steps:", warmup_steps)
    print("Early stopping patience:", PATIENCE)
    print("MxDNA conversion frozen: True")
    print("MxDNA insertion point: After GROVER layer 3")

    print("\nStarting training...")

    best_auc = -1
    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    for epoch in range(EPOCHS):

        model.train()

        # Keep the frozen MxDNA conversion layer in eval mode.
        model.conversion.eval()

        total_train_loss = 0

        for batch in train_loader:

            input_ids = batch[
                "input_ids"
            ].to(DEVICE)

            attention_mask = batch[
                "attention_mask"
            ].to(DEVICE)

            special_tokens_mask = batch[
                "special_tokens_mask"
            ].to(DEVICE)

            labels = batch[
                "labels"
            ].to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(
                input_ids,
                attention_mask,
                special_tokens_mask
            )

            loss = criterion(
                logits,
                labels
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                trainable_parameters,
                max_norm=1.0
            )

            optimizer.step()
            scheduler.step()

            total_train_loss += (
                loss.item() * labels.size(0)
            )

        train_loss = (
            total_train_loss / len(train_dataset)
        )

        val_metrics = evaluate(
            model,
            val_loader,
            criterion
        )

        print(
            f"EPOCH {epoch + 1}/{EPOCHS}"
        )

        print(
            f"Training loss:   {train_loss:.4f}"
        )

        print(
            f"Validation loss: {val_metrics['loss']:.4f}"
        )

        print(
            f"Accuracy:        {val_metrics['accuracy']:.4f}"
        )

        print(
            f"Precision:       {val_metrics['precision']:.4f}"
        )

        print(
            f"Recall:          {val_metrics['recall']:.4f}"
        )

        print(
            f"F1:              {val_metrics['f1']:.4f}"
        )

        print(
            f"ROC-AUC:         {val_metrics['roc_auc']:.4f}"
        )

        print(
            f"Residual gate:   {model.residual_gate.item():.6f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            **val_metrics,
            "residual_gate": model.residual_gate.item()
        })

        # Best checkpoint.
        if val_metrics["roc_auc"] > best_auc:

            best_auc = val_metrics["roc_auc"]

            best_epoch = epoch + 1

            epochs_without_improvement = 0

            checkpoint_path = os.path.join(
                OUTPUT_DIR,
                "best_model.pt"
            )

            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": model.state_dict(),
                    "best_validation_auc": best_auc,
                    "grover_checkpoint": GROVER_CHECKPOINT,
                    "mxdna_path": MXDNA_PATH,
                    "max_length": MAX_LENGTH,
                    "residual_gate": model.residual_gate.item(),
                    "frozen_mxdna_conversion": True
                },
                checkpoint_path
            )

            print("\nBest integrated model checkpoint saved.")

        else:

            epochs_without_improvement += 1

            print(
                "\nNo validation ROC-AUC improvement:",
                epochs_without_improvement,
                "/",
                PATIENCE
            )

        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "training_history.csv"
        ),
        index=False
    )

    tokenizer.save_pretrained(
        os.path.join(
            OUTPUT_DIR,
            "tokenizer"
        )
    )

    print("GROVER + MXDNA FINE-TUNING COMPLETED")
    print("Best epoch:", best_epoch)

    print(
        "Best validation ROC-AUC:",
        round(best_auc, 4)
    )

    print("\nSaved files:")

    print(
        os.path.join(
            OUTPUT_DIR,
            "best_model.pt"
        )
    )

    print(
        os.path.join(
            OUTPUT_DIR,
            "training_history.csv"
        )
    )

    print(
        os.path.join(
            OUTPUT_DIR,
            "tokenizer"
        )
    )


if __name__ == "__main__":
    main()
