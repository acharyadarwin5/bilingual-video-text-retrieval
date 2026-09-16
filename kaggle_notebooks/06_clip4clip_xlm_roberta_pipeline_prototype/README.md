# 06 · CLIP4Clip XLM-RoBERTa Pipeline Prototype

## Executive Summary & Fact Sheet

This notebook implements an **end-to-end architectural prototype and pipeline testbed** for multilingual Video-Text Retrieval based on the **CLIP4Clip framework** combined with a multilingual **XLM-RoBERTa (`xlm-roberta-base`)** text encoder. 

The notebook validates data ingestion, bilingual sentence-pair parsing (8,494 caption pairs across 751 unique videos), tokenization, temporal mean pooling with MLP projection, bidirectional contrastive cross-entropy optimization, and retrieval metric computation. 

> [!NOTE]
> **Prototype / Dry-Run Notice**: The notebook was executed with `DUMMY_MODE = True`. Vision features were simulated via random Gaussian tensors (`torch.randn(B, T, 512)`) to verify computational graph flow, batch collation, gradient propagation, and loss convergence without requiring heavy ViT video frame decoding during pipeline validation.

---

### Key Fact Table: Pipeline Specification & Configuration

| Parameter / Dimension | Configuration | Purpose / Implementation Detail |
| :--- | :--- | :--- |
| **Framework / Approach** | **CLIP4Clip (Mean-pool variant)** | Temporal aggregation over $T=8$ frames with non-linear projection |
| **Text Encoder Backbone** | **`xlm-roberta-base`** (12-layer Transformer) | 768 hidden dimension $\rightarrow$ projected to 512-d joint embedding |
| **Vision Backbone (Mock)** | Linear projection from 512-d | In dummy mode, accepts `(B, T, 512)` simulated frame features |
| **Temporal Aggregator (`temp_agg`)** | `Linear(512, 512) -> ReLU -> Linear(512, 512)` | Non-linear temporal video feature projection |
| **Joint Embedding Dimension** | **512 dimensions** (L2 normalized) | Standard CLIP-compatible feature space |
| **Data Inputs** | `english.csv`, `nepali.csv`, `annotated/unique_videos/` | Robust parsing on first comma delimiter |
| **Total Ingested Video-Caption Pairs** | **8,494 pairs** (4,247 EN + 4,247 NE) | Covering 751 unique video identifiers |
| **Batch Size & Epochs** | **Batch Size: 4**, **Epochs: 5** | 2,124 batches per epoch (10,620 total training steps) |
| **Learning Rate & Optimizer** | **$2 \times 10^{-5}$ (Adam)** | Standard fine-tuning rate for RoBERTa embeddings |
| **Loss Objective** | **Bidirectional Symmetric Cross-Entropy** | $\mathcal{L} = \frac{1}{2}(\mathcal{L}_{v \to t} + \mathcal{L}_{t \to v})$ with logit scale factor $\times 10.0$ |

---

### Key Fact Table: Execution & Sanity Check Outputs

| Stage / Metric | Observed Value | Interpretation & Context |
| :--- | :---: | :--- |
| **Training Steps Executed** | **10,620 steps** (5 full epochs) | Smooth convergence curve displayed in `Training Loss` plot |
| **Inner-Batch Test Size** | $N = 4$ samples | Single batch evaluated post-training (`batch_size = 4`) |
| **Inner-Batch Video-to-Text (V2T)** | **R@1: 25.0%**, **R@5: 100.0%**, **MRR: 0.5208** | In a $4 \times 4$ matrix, chance R@1 is 25.0% |
| **Inner-Batch Text-to-Video (T2V)** | **R@1: 25.0%**, **R@5: 100.0%**, **MRR: 0.5208** | Demonstrates symmetric matrix diagonal ranks |
| **Qualitative Search Test** | Query: *कुर्था लगाएकी महिला आफ्नो काममा व्यस्त छिन्...* | Retrieved video: `others123_others (120)_clip_096.mp4` |

---

## Methodology & Architectural Workflow

```mermaid
flowchart TD
    A["Data Ingestion<br/>(english.csv + nepali.csv -> 8,494 samples)"] --> B["MultimodalDataset & PyTorch DataLoader<br/>(Extract 8 frames/clip, max_length=64 tokens)"]
    B --> C["XLM-RoBERTa Text Encoder<br/>(768d pooled output -> Linear projection -> 512d)"]
    B --> D["Vision Pipeline (Dummy ViT Features)<br/>(8 frames x 512d -> Linear projection -> 512d)"]
    D --> E["CLIP4Clip Temporal Aggregator<br/>(Temporal Mean Pool -> Linear-ReLU-Linear MLP)"]
    C --> F["L2 Normalization & Scaled Cosine Similarity<br/>(Logits = 10.0 * V @ T.T)"]
    E --> F
    F --> G["Bidirectional InfoNCE / Cross-Entropy Loss<br/>(Loss = 0.5 * (CrossEntropy(V, labels) + CrossEntropy(T, labels)))"]
    G --> H["Adam Optimizer Step (lr=2e-5, 5 Epochs)"]
```

1. **Multilingual Text Modeling**:
   - Uses `xlm-roberta-base` to encode multilingual captions. Extracts pooled sentence representation (or `last_hidden_state[:, 0]`) and projects through a linear layer to 512 dimensions with L2 normalization.
2. **CLIP4Clip Mean Pooling Aggregator**:
   - Averages temporal features across the frame sequence, followed by an MLP transformation (`temp_agg`), mirroring the baseline temporal aggregation of the CLIP4Clip architecture.
3. **Contrastive Objective**:
   - Implements scaled cosine similarity matrix with temperature scaling ($10.0$). Computes bidirectional cross-entropy loss against identity ground-truth targets.

---

## Output Artifacts Specification

| File / Artifact | Type | Description |
| :--- | :--- | :--- |
| `06_clip4clip_xlm_roberta_pipeline_prototype.ipynb` | Jupyter Notebook | Complete documented pipeline implementation with inline plots. |
| `Training Loss Plot` (embedded) | Matplotlib PNG | 5-epoch training loss trajectory showing optimization stability. |
| `Similarity Heatmap` (embedded) | Seaborn Heatmap | $4 \times 4$ cosine similarity matrix showing inner-batch dot products. |
| `Sample Retrieval Exhibit` (embedded) | Matplotlib Figure | Matched video frame visualization for a sample Devanagari query. |
