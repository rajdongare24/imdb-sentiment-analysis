# IMDb Sentiment Analysis: Custom Transformer vs DistilBERT

A comparative study of a **Transformer encoder implemented from scratch in PyTorch** and a **pretrained DistilBERT model fine-tuned** for binary sentiment classification on the IMDb movie review dataset.

## Overview

This project explores two approaches to sentiment analysis:

1. **Custom Transformer:** Built an encoder-only Transformer architecture from scratch using PyTorch, including token embeddings, positional encoding, multi-head self-attention, feed-forward networks, residual connections, and layer normalization.
2. **DistilBERT:** Fine-tuned the pretrained `distilbert-base-uncased` model using the Hugging Face Transformers library.

The objective was to understand Transformer architecture through implementation and evaluate how a custom model compares with a pretrained language model.

## Models

### 1. Custom Transformer (From Scratch)

Implemented the main Transformer components manually:

- Word embeddings
- Sinusoidal positional encoding
- Scaled dot-product self-attention
- Multi-head attention
- Padding masks
- Feed-forward neural networks
- Residual connections and layer normalization
- Masked mean pooling for classification

**Configuration:**

| Parameter | Value |
|---|---|
| Architecture | Encoder-only Transformer |
| Embedding dimension | 128 |
| Maximum sequence length | 256 |
| Vocabulary size | 10,000 |
| Number of attention heads | 4 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Epochs | 10 |

### 2. DistilBERT (Fine-tuning)

Fine-tuned the pretrained `distilbert-base-uncased` model for binary sentiment classification.

Implementation includes:

- Pretrained DistilBERT tokenizer
- Dynamic padding using `DataCollatorWithPadding`
- Fine-tuning with Hugging Face Transformers
- AdamW optimizer
- Validation-based checkpoint selection
- Evaluation on the held-out test set

**Configuration:**

| Parameter | Value |
|---|---|
| Model | distilbert-base-uncased |
| Architecture | Pretrained Transformer encoder |
| Maximum sequence length | 256 |
| Batch size | 16 |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Epochs | 3 |
| Pretrained weights | Yes |

**Download/Access:** [Hugging Face Model](https://huggingface.co/rajdongare24/imdb-distilbert-sentiment)

## Dataset

**IMDb Movie Reviews Dataset**

- 50,000 movie reviews
- 25,000 training reviews
- 25,000 test reviews
- Binary sentiment classification

| Label | Sentiment |
|---|---|
| 0 | Negative |
| 1 | Positive |

Dataset: [IMDb Dataset on Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb)

For DistilBERT, the training data was further divided into training and validation subsets. The original test set was kept separate for final evaluation.

## Results

| Metric | Custom Transformer | DistilBERT |
|---|---:|---:|
| Test Accuracy | 83.59% | 90.86% |
| Precision | 83.44% | 89.47% |
| Recall | 83.82% | 92.62% |
| F1-Score | 83.63% | 91.02% |

DistilBERT achieved higher performance across all reported evaluation metrics.

The results demonstrate the advantage of fine-tuning a pretrained language model compared with training a smaller custom Transformer from scratch on the same task.

Detailed results: [`results/comparison.xlsx`](results/comparison.xlsx)

## Project Structure

```text
imdb-sentiment-analysis/
│
├── README.md
├── requirements.txt
│
├── notebooks/
│   ├── IMDB_Transformer.ipynb
│   └── IMDB_DistilBert.ipynb
│
├── model/
│   └── best_imdb_transformer.pth
│
└── results/
    └── comparison.csv
```

## Installation

Clone the repository:

```bash
git clone rajdongare24/imdb-sentiment-analysis
cd imdb-sentiment-analysis
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

The experiments are available in the Jupyter notebooks.

1. Open `notebooks/IMDB_Transformer.ipynb` to explore the custom Transformer implementation.
2. Open `notebooks/IMDB_DistilBert.ipynb` to explore DistilBERT fine-tuning.
3. Run the notebook cells to reproduce the experiments and evaluate the models.

A GPU is recommended for faster training.

## Key Learnings

Through this project, I gained practical experience with:

- Understanding and implementing Transformer architecture from scratch.
- Building multi-head self-attention and positional encoding.
- Handling variable-length text sequences and padding masks.
- Training and evaluating neural networks using PyTorch.
- Fine-tuning pretrained language models.
- Using validation loss for checkpoint selection.
- Comparing custom deep learning architectures with pretrained models.

## Future Improvements

- Experiment with different Transformer configurations.
- Compare inference speed and model size.
- Evaluate additional pretrained language models.
- Explore error analysis and performance on different review lengths.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

---

**Author:** Raj Dongare

*Built as a hands-on deep learning project to explore Transformer architectures and pretrained language models.*
