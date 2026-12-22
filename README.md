# Overview

This project is for the CISC 5001 honors course at Brooklyn College. It uses a small dataset of the hg38 human reference genome, and was an experiment in hopes of addressing GROVER's byte-pair encoding weakness towards rarer DNA sequences. The **fine-tuned GROVER model** is the original GROVER DNA language model with a new classification layer to classify a given DNA sequence as a tandem repeat or not. The **fine-tuned MxDNA model** is the fine-tuned model with integration layers for providing compatible input to the MxDNA conversion layer from their model. The **frozen MxDNA model** is the previous model, but several components are frozen. The two most important models are the fine-tuned GROVER model and the frozen MxDNA integrated model due to their accuracy. More is available in the paper.

# Project Setup

## 1. Environment Setup

The project uses Conda to manage its Python environment and dependencies.

### Create and activate the Conda environment

```bash
conda create -n grover python=3.10 -y
conda activate grover
```

### Install PyTorch

The development environment used PyTorch 2.5.1 with CUDA 12.1 support.

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

If you do not have a compatible NVIDIA GPU, install the appropriate CPU version of PyTorch instead.

### Install additional dependencies

Install the Python packages required by the project:

```bash
pip install numpy pandas scikit-learn scipy matplotlib seaborn tqdm
pip install transformers tokenizers safetensors
pip install biopython joblib
```

Some analysis scripts may require additional packages depending on the specific experiment.

### Verify the installation

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

For GPU training, make sure CUDA is available before running the training scripts.

## 2. External Model Dependencies

This project builds on two pretrained DNA language models: **GROVER** and **MxDNA**. Their original source code and pretrained model weights are external dependencies and are not included in this GitHub repository.

These dependencies must be obtained separately before running the corresponding experiments.

### GROVER

GROVER provides the pretrained DNA language model, tokenizer, and transformer architecture used for DNA sequence representation and classification.

The project expects the GROVER model files to be available at:

```text
models/grover/
```

This directory should contain the pretrained model weights, tokenizer files, and associated model configuration.

### MxDNA

MxDNA provides the pretrained DNA representation and conversion components used in the GROVER–MxDNA integration experiments.

The project uses the MxDNA implementation and pretrained weights from the original MxDNA repository. The expected directory structure is:

```text
external/
└── MxDNA/

models/
└── mxdna/
    ├── MxDNA-core/
    └── MxDNA-full/
```

The MxDNA model weights and source files must be placed in their corresponding directories.

### Important Notes

- The original GROVER and MxDNA source code and pretrained weights are not tracked in this repository.
- The external model directories are excluded from Git to avoid committing large model files and third-party source code.
- The training and evaluation scripts depend on these external files being available at the expected paths.
- The GROVER tokenizer is retained during the integration experiments. MxDNA is integrated through its representation-conversion component rather than by replacing GROVER's tokenizer.
- Refer to the original model repositories and publications for details on obtaining the pretrained models and their licensing requirements.

---

# Project Scripts

## 3. Dataset Preparation

| Script | Path | Description |
|---|---|---|
| `build_dataset.py` | `src/dataset/` | Extracts DNA sequence windows from the human reference genome and creates labeled tandem-repeat classification examples. |
| `split_dataset.py` | `src/dataset/` | Splits the dataset into training, validation, and test sets while keeping chromosomes separated. |
| `validate_dataset.py` | `src/dataset/` | Checks the dataset for missing values, invalid sequences, and labeling inconsistencies. |

## 4. Model Training

| Script | Path | Description |
|---|---|---|
| `finetune_grover.py` | `src/training/` | Fine-tunes the pretrained GROVER DNA language model to classify DNA sequences based on tandem-repeat annotations. |
| `finetune_grover_mxdna.py` | `src/training/` | Integrates MxDNA into GROVER using custom projection layers and a learnable mixing weight. Trains GROVER and the integration layers while keeping MxDNA frozen. |
| `finetune_frozen_grover_mxdna.py` | `src/training/` | Trains only the integration layers while keeping both pretrained models and the classification head frozen. |
| `train_classifier.py` | `src/training/` | Trains a classification model using previously extracted DNA sequence embeddings. |
| `train_kmer_classifier.py` | `src/training/` | Trains a classifier using DNA k-mer features instead of pretrained language-model representations. |

## 5. Model Evaluation

| Script | Path | Description |
|---|---|---|
| `evaluate_finetuned.py` | `src/evaluation/` | Evaluates the fine-tuned GROVER baseline using classification metrics and prediction results. |
| `evaluate_grover_mxdna.py` | `src/evaluation/` | Evaluates the first GROVER–MxDNA integration experiment. |
| `evaluate_frozen_grover_mxdna.py` | `src/evaluation/` | Evaluates the frozen GROVER–MxDNA experiment and compares its predictions with the original GROVER classifier. |
| `evaluate_final.py` | `src/evaluation/` | Performs final model evaluation. The exact model and evaluation procedure need source-code verification. |
| `evaluate_kmer_final.py` | `src/evaluation/` | Evaluates the trained k-mer classification model. |

## 6. Embedding Extraction and Comparison

| Script | Path | Description |
|---|---|---|
| `extract_embeddings.py` | `src/embeddings/` | Extracts numerical representations of DNA sequences using GROVER. |
| `extract_dataset_embeddings.py` | `src/embeddings/` | Extracts and saves GROVER embeddings for the classification dataset. |
| `compare_embeddings.py` | `src/embeddings/` | Compares numerical representations generated by different embedding approaches. |

## 7. Attention Analysis

| Script | Path | Description |
|---|---|---|
| `analyze_attention.py` | `src/analysis/attention/` | Examines attention patterns within GROVER to investigate how the model processes DNA sequences. |
| `analyze_real_attention.py` | `src/analysis/attention/` | Extracts actual transformer attention weights to study relationships between DNA tokens. |

## 8. Tokenization Analysis

| Script | Path | Description |
|---|---|---|
| `analyze_tokenization.py` | `src/analysis/tokenization/` | Examines how GROVER divides DNA sequences into tokens and how tokenization relates to tandem-repeat patterns. |
| `inspect_tokenization.py` | `src/analysis/tokenization/` | Displays tokenization results for individual DNA sequences. |
| `analyze_error_tokenization.py` | `src/analysis/tokenization/` | Investigates how GROVER tokenizes incorrectly classified sequences. |
| `compare_low_copy_tokenization.py` | `src/analysis/tokenization/` | Compares tokenization patterns in low-copy tandem repeats to investigate potential classification difficulties. |

## 9. Classification Error Analysis

| Script | Path | Description |
|---|---|---|
| `analyze_finetuned_errors.py` | `src/analysis/errors/` | Examines DNA sequences incorrectly classified by the original fine-tuned GROVER model. |
| `analyze_frozen_grover_mxdna.py` | `src/analysis/errors/` | Investigates how MxDNA integration changes GROVER's predictions and classification behavior. |
| `analyze_repeat_error_characteristics.py` | `src/analysis/errors/` | Studies tandem-repeat characteristics associated with incorrect classifications. |

## 10. Sequence Structure Analysis

| Script | Path | Description |
|---|---|---|
| `analyze_repeat_structure.py` | `src/analysis/sequence_structure/` | Examines tandem-repeat structural properties and their relationship to model performance. |
| `analyze_structure_correlations.py` | `src/analysis/sequence_structure/` | Investigates relationships between repeat characteristics and classification results. |
| `analyze_within_motif_correlations.py` | `src/analysis/sequence_structure/` | Examines relationships between repeat characteristics and classification performance within motif groups. |
| `analyze_repeat_shuffling.py` | `src/analysis/sequence_structure/` | Tests how rearranging DNA sequence patterns affects model predictions. |
| `analyze_leave_one_motif_out.py` | `src/analysis/sequence_structure/` | Investigates model performance when particular tandem-repeat motif groups are excluded from training. |
| `analyze_occlusion.py` | `src/analysis/sequence_structure/` | Tests how hiding specific sequence regions affects model predictions. |
| `analyze_sliding_occlusion.py` | `src/analysis/sequence_structure/` | Uses a sliding-window approach to investigate which DNA regions influence classification predictions. |

## 11. Statistical and Subgroup Analysis

| Script | Path | Description |
|---|---|---|
| `analyze_cluster_bootstrap.py` | `src/analysis/statistics/` | Uses cluster-based bootstrap sampling to estimate uncertainty in model performance measurements. |
| `analyze_validation_subgroups.py` | `src/analysis/statistics/` | Compares GROVER and GROVER–MxDNA performance across repeat-copy counts, motif lengths, and GC-content groups. |
