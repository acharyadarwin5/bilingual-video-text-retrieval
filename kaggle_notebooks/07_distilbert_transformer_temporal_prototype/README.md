# 07 · DistilBERT Transformer Temporal Aggregator Prototype

## Executive Summary & Fact Sheet

This notebook tests an alternative lightweight multilingual video-text retrieval design using **`distilbert-base-multilingual-cased`** for text encoding combined with a **CLIP4Clip-style Transformer Encoder temporal aggregator (`PostEncoderAggregator`)** equipped with a learnable `[CLS]` token to pool multi-frame video sequences.

The notebook serves as a prototype testbed to assess whether a smaller, distilled multilingual text backbone with token-level sequence pooling can provide fast, memory-efficient retrieval on the 751 unique videos and 8,494 caption pairs.

> [!NOTE]
> **Prototype Execution**: This notebook was run with synthetic video features (`torch.randn(MAX_FRAMES, 3, 224, 224)`) to validate sequence concatenation with the learnable `[CLS]` token, transformer attention masking, and loss backpropagation across 5 epochs.

---

### Key Fact Table: Architecture & Training Configuration

| Parameter / Layer | Value / Specification | Technical Role |
| :--- | :--- | :--- |
| **Text Backbone** | **`distilbert-base-multilingual-cased`** | 6-layer Transformer, 768 hidden dimension, 119 languages |
| **Max Text Sequence Length** | **128 tokens** | Accommodates longer multilingual descriptive fragments |
| **Temporal Aggregator** | **`PostEncoderAggregator` (Transformer)** | Models temporal frame interactions with learnable `[CLS]` token |
| **Aggregator Structure** | `TransformerEncoderLayer(d_model, nhead=8, dim_feedforward=d_model*4)` | Prepend `[CLS]` $\rightarrow$ Transformer $\rightarrow$ Extract `x[:, 0]` |
| **Frame Sampling** | $T = 8$ frames per video | Input shape: `(Batch, Frames, Dim)` $\rightarrow$ `(Batch, Dim)` |
| **Dataset Size** | **8,494 caption-video pairs** across **751 videos** | 4,247 English + 4,247 Nepali annotations |
| **Batch Size & Epochs** | **Batch Size: 4**, **Epochs: 5** | 2,124 batches/epoch (10,620 total training iterations) |
| **Optimizer & Learning Rate** | **Adam ($lr = 2 \times 10^{-5}$)** | Standard fine-tuning rate |
| **Loss Function** | **Symmetric Cross-Entropy (Contrastive)** | Symmetric matrix alignment over batch dot-products |

---

### Key Fact Table: Batch Evaluation Metrics ($N=100$ Queries)

Evaluated on a sample evaluation subset of 100 queries:

| Metric | Score | Context / Analysis |
| :--- | :---: | :--- |
| **Recall@1 (R@1)** | **2.0%** | Chance on 100 items is 1.0% |
| **Recall@5 (R@5)** | **7.0%** | Top-5 retrieval accuracy |
| **Recall@10 (R@10)** | **15.0%** | Top-10 discovery rate |
| **Mean Reciprocal Rank (MRR)** | **0.0670** | Reciprocal position across 100 test candidates |

---

## Methodology & Architectural Workflow

```mermaid
flowchart TD
    A["Raw Captions (EN + NE, max_len=128)"] --> B["DistilBERT Multilingual Tokenizer & Encoder"]
    B --> C["Text Embeddings (Normalized 768d)"]
    D["Sampled Video Frames (8 frames)"] --> E["Vision Features (B, T, D)"]
    F["Learnable [CLS] Token (1, 1, D)"] --> G["Prepend [CLS] -> (B, T+1, D)"]
    E --> G
    G --> H["TransformerEncoder (Multi-Head Self-Attention over Frames)"]
    H --> I["Extract [CLS] Index 0 (Video Summary Vector)"]
    C --> J["Scaled Dot-Product Similarity (V @ T.T)"]
    I --> J
    J --> K["Bidirectional Cross-Entropy Contrastive Loss"]
    K --> L["Adam Optimizer Step"]
```

1. **Transformer Encoder Temporal Aggregator**:
   - Rather than simple mean or max pooling, introduces a learnable `[CLS]` summary token prepended to the frame sequence `(B, T+1, D)`.
   - The Transformer encoder computes full temporal self-attention across frames and the summary token, allowing non-linear cross-frame context fusion before pooling.
2. **DistilBERT Multilingual Encoder**:
   - Leverages WordPiece tokenization with a 128-token context window to encode Nepali Devanagari and English captions with lower compute overhead than full XLM-RoBERTa Large models.

---

## Output Artifacts Specification

| File / Artifact | Type | Description |
| :--- | :--- | :--- |
| `07_distilbert_transformer_temporal_prototype.ipynb` | Jupyter Notebook | Executed notebook with training loop, `PostEncoderAggregator`, and similarity heatmap. |
| `Similarity Matrix (Sampled Batch)` (embedded) | Seaborn Heatmap | $10 \times 10$ slice of the inner-batch similarity matrix. |
