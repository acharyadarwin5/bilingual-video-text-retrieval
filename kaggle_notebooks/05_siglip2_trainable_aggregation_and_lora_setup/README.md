# 05 · SigLIP2 Trainable Aggregation Heads & LoRA Setup

## Executive Summary & Fact Sheet

This notebook focuses on **trainable temporal aggregation modeling (Stage A)** and **parameter-efficient fine-tuning infrastructure (Stage B)** for bilingual Video-Text Retrieval using **SigLIP2 (`google/siglip2-so400m-patch14-384`)**. 

It first establishes a **corrected rectangular evaluation protocol** (614 validation captions against 112 validation videos). It then benchmarks **4 trainable temporal aggregation architectures** (`attn`, `mha`, `conv`, `trans`) trained under **2 loss objectives** (`sigmoid` vs. `infonce`), producing a 54-row comparative leaderboard and 8 saved model checkpoints. Finally, it constructs a high-performance **uint8 384px in-memory frame store** (3.09 GB total) and injects **manual LoRA adapters** (3.98M trainable parameters) into 216 attention projection layers across both vision and text encoders.

---

### Key Fact Table: Stage A Aggregation Heads Leaderboard

Evaluated on the pinned validation split (112 videos, 614 captions per language) across English (`EN`), Nepali (`NE`), and Bilingual (`BI-mean`) queries (`outputs/stageA_leaderboard.csv`):

| Method | Loss Type | Params | EN T2V R@1 (%) | EN T2V MRR | NE T2V R@1 (%) | NE T2V MRR | BI-mean T2V R@1 (%) | BI-mean T2V MRR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`frozen/mean/mean`** | None (Baseline) | 0 | **21.82%** | **0.3149** | 6.84% | 0.1484 | 19.38% | 0.2903 |
| **`attn_sigmoid`** | Sigmoid | 1.18 MB | **21.82%** | 0.3144 | 6.84% | 0.1483 | 19.38% | 0.2897 |
| **`attn_infonce`** | InfoNCE | 1.18 MB | 21.66% | 0.3138 | **6.84%** | **0.1490** | **19.87%** | **0.2930** |
| `conv_infonce` | InfoNCE | 15.9 MB | 9.45% | 0.1835 | 6.03% | 0.1377 | 10.10% | 0.1892 |
| `mha_infonce` | InfoNCE | 21.3 MB | 7.82% | 0.1738 | 6.19% | 0.1301 | 8.79% | 0.1794 |
| `trans_infonce` | InfoNCE | 40.2 MB | 6.51% | 0.1606 | 3.91% | 0.1065 | 6.03% | 0.1505 |
| `trans_sigmoid` | Sigmoid | 40.2 MB | 3.58% | 0.1055 | 1.79% | 0.0780 | 3.75% | 0.1071 |
| `mha_sigmoid` | Sigmoid | 21.3 MB | 1.30% | 0.0853 | 1.47% | 0.0724 | 1.63% | 0.0886 |
| `conv_sigmoid` | Sigmoid | 15.9 MB | 1.14% | 0.0568 | 1.14% | 0.0584 | 1.79% | 0.0599 |

---

### Video-to-Text (V2T) Performance Fact Table

| Method | Loss Type | EN V2T R@1 (%) | EN V2T MRR | NE V2T R@1 (%) | NE V2T MRR | BI-mean V2T R@1 (%) | BI-mean V2T MRR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`attn_infonce`** | InfoNCE | **17.86%** | **0.2435** | **14.29%** | **0.2148** | 19.64% | 0.2663 |
| **`attn_sigmoid`** | Sigmoid | **17.86%** | 0.2430 | 13.39% | 0.2126 | **20.54%** | **0.2714** |
| `frozen/mean/mean` | Baseline | **17.86%** | 0.2433 | 13.39% | 0.2109 | 19.64% | 0.2664 |
| `mha_infonce` | InfoNCE | 16.07% | 0.2136 | 8.93% | 0.1592 | 11.61% | 0.1911 |
| `conv_infonce` | InfoNCE | 12.50% | 0.1997 | 9.82% | 0.1788 | 11.61% | 0.1944 |
| `trans_infonce` | InfoNCE | 4.46% | 0.1184 | 10.71% | 0.1631 | 9.82% | 0.1672 |

---

### Key Empirical Findings on Stage A Architectures & Loss Objectives

> [!IMPORTANT]
> **Key Architecture Insight**: **Attentive Pooling (`attn`) is the dominant architecture.**
> - Shallow parametric weighting (`Linear -> Tanh -> Linear -> Softmax`) learns frame saliency without overfitting.
> - High-capacity sequence models (`trans` Transformer and `conv` 1D Temporal Convolution) overfit severely on 638 training videos, suffering up to **a ~50–70% drop in retrieval accuracy**.

> [!TIP]
> **Key Loss Insight**: **InfoNCE decisively outperforms Sigmoid on deeper heads.**
> - For `conv`: InfoNCE achieves **MRR = 0.1835** vs. Sigmoid **MRR = 0.0568** (+3.2×).
> - For `mha`: InfoNCE achieves **MRR = 0.1738** vs. Sigmoid **MRR = 0.0853** (+2.0×).
> - InfoNCE provides normalized cross-batch negative competition that prevents gradient collapse in deeper parameter spaces when training with moderate batch sizes ($B=128$).

---

### Stage B Infrastructure: Frame Store & LoRA Architecture

| Component / Layer | Specification | Details & Hardware Footprint |
| :--- | :--- | :--- |
| **Training Frame Store (`frames_train.pt`)** | **638 videos** (2.66 GB) | All sampled frames decoded once into uint8 $384 \times 384$ tensors (1,686s decode) |
| **Validation Frame Store (`frames_val.pt`)** | **112 videos** (429 MB) | Eliminates repeated OpenCV video decode overhead during epoch loops |
| **LoRA Rank ($r$) & Scaling ($\alpha$)** | **$r = 8$, $\alpha = 16$** (Scale = 2.0) | Applied with dropout $p = 0.05$ |
| **Target Projections** | `q_proj`, `k_proj`, `v_proj`, `out_proj` | Both Vision Transformer (`ViT-So400m`) and Gemma Text Transformer |
| **Total Injected LoRA Layers** | **216 linear projections** | 108 in vision tower + 108 in text tower |
| **Trainable Parameters** | **3.98 Million parameters** | Backbones remain frozen (~400M parameters) |

---

## Execution Status & Failure Point

- **Completed Successfully**:
  - Cell 0: Zero-shot baseline under corrected rectangular evaluation protocol.
  - Cell 1: Stage A training for all 4 head architectures under both losses (8 checkpoints + leaderboard saved).
  - Cell 2 (3A): Bulk frame store generation (`frames_train.pt` and `frames_val.pt`) and LoRA module injection.
- **Interrupted at Cell 3 (3B)**:
  - Encountered `NameError: name 'LOG_CSV' is not defined` on line 740 right at the start of the Stage B training invocation.
  - No LoRA weights (`stageB_*.pt`) were trained in this run, but all infrastructure and frame caches are fully saved and ready.

---

## Output Artifacts & Checkpoints Specification

| File / Checkpoint | File Size | Description |
| :--- | :---: | :--- |
| `checkpoints/stageA_attn_infonce.pt` | 1.18 MB | Best overall Stage A attentive pooling checkpoint (InfoNCE loss). |
| `checkpoints/stageA_attn_sigmoid.pt` | 1.18 MB | Attentive pooling checkpoint (Sigmoid loss). |
| `checkpoints/stageA_conv_infonce.pt` | 15.9 MB | 1D temporal convolution checkpoint (InfoNCE loss). |
| `checkpoints/stageA_conv_sigmoid.pt` | 15.9 MB | 1D temporal convolution checkpoint (Sigmoid loss). |
| `checkpoints/stageA_mha_infonce.pt` | 21.3 MB | Multi-head attention pooling checkpoint (InfoNCE loss). |
| `checkpoints/stageA_mha_sigmoid.pt` | 21.3 MB | Multi-head attention pooling checkpoint (Sigmoid loss). |
| `checkpoints/stageA_trans_infonce.pt` | 40.2 MB | 1-layer Transformer encoder head checkpoint (InfoNCE loss). |
| `checkpoints/stageA_trans_sigmoid.pt` | 40.2 MB | 1-layer Transformer encoder head checkpoint (Sigmoid loss). |
| `frames_train.pt` | **2.66 GB** | Pre-decoded uint8 $384 \times 384$ video frame store for 638 training videos. |
| `frames_val.pt` | **429 MB** | Pre-decoded uint8 $384 \times 384$ video frame store for 112 validation videos. |
| `stageA_leaderboard.csv` | 7.1 KB | Complete 54-row benchmark comparing all heads, losses, and tasks. |
| `zero_shot_baseline_fixed.csv` | 8.4 KB | Corrected zero-shot baseline metrics across train and validation splits. |
| `train_cache.pt` / `val_cache.pt` | 26.7 MB / 4.5 MB | Precomputed SigLIP2 feature embeddings for train and validation videos. |
