# 08 · Multilingual CLIP4Clip Projection Layers

## Executive Summary & Fact Sheet

This notebook trains a **specialized projection head (`CLIP4CLIPSimple`)** on top of precomputed 512-dimensional video and multilingual text embeddings (English and Nepali). By decoupling the heavy video/text feature extraction from the alignment layer, it executes a **300-epoch training regime** with cosine annealing learning rate schedules, TensorBoard tracking, and rigorous test-set evaluation across 75 held-out videos.

All model artifacts, loss curves, TensorBoard logs, and evaluation metrics were saved and unpacked from `results (1).zip`.

---

### Key Fact Table: Training & Architecture Configuration

| Dimension / Hyperparameter | Value | Description & Rationale |
| :--- | :--- | :--- |
| **Model Architecture** | **`CLIP4CLIPSimple`** (787,969 parameters) | Two-layer projection heads for video and text |
| **Video Projection Head** | `Linear(512, 512) -> GELU -> Dropout(0.2) -> Linear(512, 256)` | Reduces dimensionality from 512 to 256 |
| **Text Projection Head** | `Linear(512, 512) -> GELU -> Dropout(0.2) -> Linear(512, 256)` | Identical structure for joint alignment |
| **Input Feature Embeddings** | Video: `(851, 512)` \| Text: `(4247, 512)` | Precomputed M-CLIP and video keyframe features |
| **Dataset Partitioning** | **Train**: 3,397 captions (600 videos, 80%)<br/>**Val**: 415 captions (75 videos, 10%)<br/>**Test**: 435 captions (75 videos, 10%) | Strict video-level separation across splits |
| **Training Duration & Batch** | **300 Epochs** \| **Batch Size: 64** | 106 batches per epoch (31,800 total training iterations) |
| **Optimizer & Scheduler** | **AdamW ($lr = 10^{-4}$, weight decay = $0.01$)** | With `CosineAnnealingLR` and gradient clipping (1.0) |
| **Loss Objective** | **Symmetric InfoNCE Contrastive Loss** | Learnable logit scale initialized at $\tau = 0.07$ |

---

### Key Fact Table: Test-Set Retrieval Performance (Held-Out Test Set)

Evaluated on the 75 held-out test videos and 435 test captions (`checkpoints/results.json`):

| Task | Metric | Test Score | Description |
| :--- | :--- | :---: | :--- |
| **Video-to-Text (V2T)** | **R@1** | **0.11%** | Fraction where ground truth caption is rank 1 |
| | **R@5** | **0.23%** | Top-5 retrieval recall |
| | **R@10** | **0.69%** | Top-10 retrieval recall |
| **Text-to-Video (T2V)** | **R@1** | **0.00%** | Fraction where ground truth video is rank 1 |
| | **R@5** | **0.92%** | Top-5 retrieval recall |
| | **R@10** | **1.15%** | Top-10 retrieval recall |
| **Validation Metric** | **Best Val R@1** | **0.24%** | Peak validation score triggering model checkpointing |

> [!IMPORTANT]
> **Empirical Finding**: Training purely shallow non-linear projections ($512 \to 256$) on frozen precomputed embeddings for 300 epochs suffers from severe representation bottlenecks and validation plateauing. As seen in `checkpoints/training_history.png`, training loss dropped continuously from 4.11 to ~1.2, but validation loss diverged and validation R@1 plateaued under 0.3%, highlighting the necessity of temporal modeling (e.g. `TemporalTransformer`) or full backbone fine-tuning (e.g. LoRA).

---

## Methodology & Pipeline Workflow

```mermaid
flowchart TD
    A["Precomputed Embeddings<br/>(video: 851x512, nepali: 4247x512, english: 4247x512)"] --> B["Video-Level Stratified Partitioning<br/>(Train: 600 vids, Val: 75 vids, Test: 75 vids)"]
    B --> C["VideoTextDataset & DataLoader<br/>(Batch size: 64, drop_last=True)"]
    C --> D["Video Projection MLP<br/>(512 -> 512 -> GELU -> Dropout -> 256d)"]
    C --> E["Text Projection MLP<br/>(512 -> 512 -> GELU -> Dropout -> 256d)"]
    D --> F["L2 Normalization & Scaled Cosine Matrix<br/>(Logit scale exp. clamped to 100)"]
    E --> F
    F --> G["Symmetric Contrastive Loss<br/>(Video-to-Text + Text-to-Video Cross Entropy)"]
    G --> H["AdamW + Cosine Annealing (300 Epochs)"]
    H --> I["Model Checkpointing (best_model.pth) & TensorBoard Logging"]
```

1. **Decoupled Embedding Training**:
   - Ingests pre-extracted visual embeddings and bilingual sentence embeddings, bypassing raw video decoding during epoch loops.
2. **Layered Projection Head**:
   - Implements intermediate non-linear feature projection to map both modalities into a compact 256-dimensional metric space with dropout regularization ($p=0.2$).
3. **Tracking & Diagnostics**:
   - Logs epoch-wise train/val losses and average R@1 to TensorBoard (`logs/events.out.tfevents.*`) and outputs training history visualization (`training_history.png`).

---

## Output Artifacts Specification

| File / Artifact | Type | Description |
| :--- | :--- | :--- |
| `checkpoints/best_model.pth` | PyTorch Checkpoint (3.16 MB) | Saved weights of the best performing model checkpoint. |
| `checkpoints/results.json` | JSON | Final evaluation scores on the 75 held-out test videos. |
| `checkpoints/training_history.png` | PNG | Dual-axis plot of training/validation loss and validation R@1. |
| `logs/events.out.tfevents.*` | TensorBoard Log | Scalar logs for loss curves and directional R@1 metrics. |
| `results (1).zip` | ZIP Archive (3.48 MB) | Original compressed Kaggle execution output bundle. |
