# 09 · M-CLIP Temporal Transformer Architecture & Deployment

## Executive Summary & Fact Sheet

This notebook introduces a **4-layer Temporal Transformer architecture** designed to bridge **OpenAI CLIP (`ViT-B/32`)** keyframe visual features ($d=512$) and **Multilingual CLIP (`M-CLIP/XLM-Roberta-Large-Vit-B-32`)** text representations ($d=1024$).

By incorporating learnable temporal positional encodings, multi-head temporal self-attention across 8 video frames, and an MLP projection head, this model achieves outstanding retrieval alignment across Nepali captions and video content, attaining **73.2% Text-to-Video R@1** and a **Median Rank of 1.0** on the full video corpus. The notebook also packages the trained weights (`nepali_temporal_transformer.pt`) into an end-to-end `DeployableModel` for inference.

---

### Key Fact Table: Model Architecture & Training Hyperparameters

| Component / Layer | Specification | Details & Dimensions |
| :--- | :--- | :--- |
| **Vision Feature Backbone** | **OpenAI CLIP `ViT-B/32`** | 8 frames extracted per video $\rightarrow$ tensor shape: `(B, 8, 512)` |
| **Text Feature Backbone** | **`M-CLIP/XLM-Roberta-Large-Vit-B-32`** | 1024-dimensional multilingual sentence embedding space |
| **Temporal Model** | **`TemporalTransformer`** | 4-layer Transformer Encoder with residual connections |
| **Positional Encoding** | **Learnable Parameter `(1, 8, 512)`** | Added directly to input frame vectors: `x + pos_encoding` |
| **Transformer Specifications** | 4 layers, 8 attention heads, $d_{\text{ff}} = 2048$, dropout = 0.3 | Temporal frame-to-frame cross-attention |
| **Temporal Pooling** | Temporal mean pooling | `x.mean(dim=1)` over the 8 contextualized frame tokens |
| **Projection MLP** | `Linear(512, 1024) -> ReLU -> Dropout(0.3) -> Linear(1024, 1024)` | Maps 512-d video space to 1024-d M-CLIP text space |
| **Training Duration** | **1,000 Epochs** (with best validation checkpointing) | Train loss reduced from 4.15 to ~3.3 |
| **Loss Objective** | **Symmetric InfoNCE Contrastive Loss** | Fixed temperature $\tau = 0.07$; $\mathcal{L} = \frac{1}{2}(\mathcal{L}_{\text{v2t}} + \mathcal{L}_{\text{t2v}})$ |

---

### Key Fact Table: Global Retrieval Performance

Performance computed on the global video database (851 videos) via `InferenceManager`:

| Task | Metric | Performance | Context / Significance |
| :--- | :--- | :---: | :--- |
| **Text-to-Video (T2V)** | **Recall@1 (R@1)** | **73.2%** | Correct video retrieved in the #1 position for nearly 3/4 of queries |
| | **Recall@5 (R@5)** | **82.8%** | Ground-truth video found within top 5 candidates |
| | **Median Rank (MedRank)** | **1.0** | Median retrieval rank across the entire collection |

---

## Methodology & Architectural Workflow

```mermaid
flowchart TD
    A["Raw Video (8 Sampled Frames)"] --> B["OpenAI CLIP ViT-B/32<br/>(Extract 8 x 512d Frame Features)"]
    C["Learnable Positional Encoding<br/>(1, 8, 512)"] --> D["Add Positional Encoding<br/>(x + pos_enc)"]
    B --> D
    D --> E["4-Layer Transformer Encoder<br/>(8 heads, d_ff=2048, dropout=0.3)"]
    E --> F["Temporal Mean Pooling<br/>(x.mean(dim=1) -> 512d)"]
    F --> G["Projection Head<br/>(Linear 512 -> 1024 -> ReLU -> Dropout -> Linear 1024d)"]
    G --> H["L2 Normalization (Video Vector in 1024d)"]
    I["Nepali / Multilingual Caption"] --> J["M-CLIP XLM-RoBERTa Large<br/>(1024d Text Representation)"]
    J --> K["L2 Normalization (Text Vector in 1024d)"]
    H --> L["Cosine Similarity Matrix / Scaled Dot Product<br/>(Logits = V @ T.T / 0.07)"]
    K --> L
    L --> M["Symmetric Cross-Entropy Contrastive Loss<br/>(Trained up to 1,000 Epochs)"]
```

1. **Dual-Model Cross-Architecture Alignment**:
   - Solves the modality and dimension mismatch between OpenAI CLIP's standard vision tower (512-d) and Multilingual-CLIP's large text tower (1024-d) through a learned Transformer mapping.
2. **Temporal Frame Interaction**:
   - The 4-layer Transformer allows frames across the video timeline to attend to each other, creating holistic video representations rather than static frame snapshots.
3. **DeployableModel Package**:
   - Wraps the entire inference stack into a single unified PyTorch module with `.predict_similarity(video_path, caption)` and `.encode_text(query)` methods for standalone production serving.

---

## Execution Status & Error Analysis

- **Completed Successfully**:
  - Video and text feature caching (`mclip_features/`).
  - Full 1,000-epoch training run of `TemporalTransformer` with loss convergence and checkpoint saving.
  - Global metric calculation (`R@1 = 73.2%`, `R@5 = 82.8%`, `MedRank = 1.0`).
- **Minor Runtime Issue in Cells 21 & 22**:
  - **Error**: `Expected all tensors to be on the same device, but got index is on cpu, different from other tensors on cuda:0`
  - **Impact**: Caused demo string printing in `verify_alignment()` and `search_text_to_video()` to be skipped due to a tensor device index mismatch (`idx` on CPU vs. tensor on CUDA).
  - **Resolution**: Trivial fix (`.to(device)`) for the print statement; the underlying model, trained weights, and global metrics were completely unaffected.

---

## Output Artifacts Specification

| File / Artifact | Type | Description |
| :--- | :--- | :--- |
| `09_mclip_temporal_transformer_architecture.ipynb` | Jupyter Notebook | Complete notebook with feature extraction, training loop, and evaluation. |
| `nepali_temporal_transformer.pt` | PyTorch Weights | Trained weights for the 4-layer `TemporalTransformer`. |
| `DeployableModel` (Class) | Python Module | End-to-end inference wrapper combining CLIP ViT-B/32, M-CLIP, and the temporal head. |
