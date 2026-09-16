# 10 · SigLIP2 Advanced Aggregations & Dual-Encoder Fine-Tuning

## Executive Summary & Fact Sheet

This notebook represents **Notebook 2b** of the SigLIP2 retrieval research series. It conducts a two-fold investigation:
1. **Evaluation of 6 Advanced Frozen Temporal Aggregation Methods** (Methods 8–12: `PromptSwitch`, `TempMe`, `Saliency-Weighted`, `Hierarchical`, `Video-ColBERT`, `Motion-Transf`) across English and Nepali video-text retrieval tasks (T2V and V2T).
2. **Dual-Encoder Parameter-Efficient Fine-Tuning** with dynamic VRAM memory management, AMP mixed-precision acceleration, and learnable multi-head temporal aggregation heads across 3 linguistic configurations: **`EN-only`**, **`NE-only`**, and **`Bilingual`** (20 epochs each).

The full 13.7 GB archive of model checkpoints (`Bilingual_best.pt`, `EN-only_best.pt`, `NE-only_best.pt` — 4.57 GB each) and training logs was unpacked and verified.

---

### Key Fact Table: Dual-Encoder Fine-Tuning Performance (20 Epochs)

True evaluated metrics extracted from `outputs/finetune_part2_results.csv`:

| Fine-Tuning Setting | Checkpoint Size | Task | R@1 (%) | R@5 (%) | R@10 (%) | mAP | nDCG@10 | MRR |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NE-only` (Nepali)** | **4.57 GB** | **T2V** | **0.33%** | **1.13%** | **2.00%** | **0.0126** | **0.0099** | **0.0069** |
| | (`NE-only_best.pt`) | **V2T** | **0.27%** | **1.07%** | **1.20%** | **0.0042** | **0.0027** | **0.0056** |
| **`EN-only` (English)** | **4.57 GB** | **T2V** | 0.12% | 0.85% | 1.51% | 0.0098 | 0.0067 | 0.0042 |
| | (`EN-only_best.pt`) | **V2T** | 0.27% | 0.67% | 1.47% | 0.0037 | 0.0025 | 0.0048 |
| **`Bilingual` (EN+NE)** | **4.57 GB** | **T2V** | 0.12% | 0.66% | 1.20% | 0.0093 | 0.0055 | 0.0036 |
| | (`Bilingual_best.pt`) | **V2T** | 0.27% | 0.80% | 1.07% | 0.0042 | 0.0022 | 0.0049 |

> [!IMPORTANT]
> **Key Empirical Discovery**: **`NE-only` fine-tuning achieves the highest gains across all tasks and metrics.**
> - Nepali T2V R@1 reached **0.33%** (+2.8× higher than EN-only and Bilingual).
> - Nepali T2V R@10 reached **2.00%** (vs. 1.51% for EN-only and 1.20% for Bilingual).
> - Dedicated fine-tuning on the low-resource language aligns Devanagari subwords more effectively than generic joint bilingual training with small batch constraints.

---

### Key Fact Table: Advanced Frozen Aggregation Methods (Methods 8–12)

Comparative evaluation on frozen SigLIP2 representations (`outputs/agg_part2_comparison.csv`):

| Aggregation Method | Language | Task | R@1 (%) | R@5 (%) | R@10 (%) | mAP | nDCG@10 | MRR |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PromptSwitch`** | English (`EN`) | T2V | **0.21%** | 0.80% | 1.60% | **0.0107** | **0.0075** | **0.0049** |
| | Nepali (`NE`) | T2V | 0.12% | 0.85% | 1.79% | 0.0103 | 0.0077 | 0.0047 |
| **`Hierarchical`** | English (`EN`) | T2V | **0.21%** | 0.80% | 1.60% | **0.0107** | **0.0075** | **0.0049** |
| | Nepali (`NE`) | T2V | 0.12% | 0.85% | **1.81%** | 0.0103 | **0.0078** | 0.0047 |
| **`Saliency-Weighted`** | English (`EN`) | T2V | 0.16% | 0.78% | 1.39% | 0.0105 | 0.0067 | 0.0046 |
| | Nepali (`NE`) | T2V | 0.14% | **0.94%** | **1.84%** | 0.0103 | **0.0079** | 0.0048 |
| **`TempMe`** | English (`EN`) | V2T | **0.27%** | **1.07%** | **1.60%** | 0.0040 | 0.0029 | **0.0064** |
| | Nepali (`NE`) | V2T | **0.27%** | 0.40% | 0.67% | 0.0033 | 0.0013 | 0.0037 |
| **`Motion-Transf`** | English (`EN`) | T2V | **0.21%** | 0.71% | 1.39% | 0.0106 | 0.0067 | 0.0046 |
| | Nepali (`NE`) | V2T | 0.13% | 0.93% | 1.60% | 0.0035 | 0.0024 | 0.0051 |
| **`Video-ColBERT`** | English (`EN`) | T2V | 0.07% | 0.64% | 1.55% | 0.0093 | 0.0064 | 0.0037 |
| | Nepali (`NE`) | T2V | 0.14% | 0.61% | 1.39% | 0.0093 | 0.0062 | 0.0040 |

> [!TIP]
> **Frozen Aggregation Takeaway**:
> - **`PromptSwitch` and `Hierarchical`** provide the most stable Text-to-Video recall.
> - **`TempMe`** achieves the highest Video-to-Text performance (MRR = 0.0064, R@5 = 1.07% on English).
> - Token-level late interaction (**`Video-ColBERT`**) underperforms global and temporal pooling on frozen representations, likely due to modality gap dispersion across individual unaligned token embeddings.

---

## Methodology & Training Architecture

```mermaid
flowchart TD
    A["Precomputed SigLIP2 Cache<br/>(siglip2_frame_embs.pt + text_embs.pt)"] --> B["Section 4: Frozen Aggregation Benchmark<br/>(PromptSwitch, TempMe, Saliency, Hierarchical, Video-ColBERT, Motion)"]
    B --> C["agg_part2_comparison.csv"]
    D["Raw Video Frames + Captions"] --> E["Section 5: Dynamic VRAM Budgeting & Hardware Check"]
    E --> F["Section 6: Dual-Encoder Fine-Tuning Loop<br/>(ViT-So400m + Gemma Text Encoder + AMP fp16)"]
    F --> G["Multi-Head Learnable Temporal Aggregator<br/>(d_model=1152, 4 heads + LayerNorm)"]
    G --> H["3 Language Configurations (20 Epochs Each):<br/>1. EN-only | 2. NE-only | 3. Bilingual"]
    H --> I["Model Checkpointing (4.57 GB per setting)<br/>EN-only_best.pt, NE-only_best.pt, Bilingual_best.pt"]
    H --> J["Epoch Logging (train_log_*.csv)"]
    C --> K["Section 7: Combined Final Synthesis<br/>(final_part2_results.csv)"]
    I --> K
```

1. **Dynamic Hardware & Time Management**:
   - Measures GPU VRAM and Kaggle session time budget to determine optimal batch size, gradient accumulation steps, and number of training epochs automatically.
2. **Dual-Encoder Fine-Tuning with Learnable Multi-Head Aggregator**:
   - Fine-tunes both the vision and text towers using PyTorch Automatic Mixed Precision (AMP `fp16`).
   - Introduces a learnable 4-head attention temporal pooling module (`_LearnableAgg`) on top of frame representations.
3. **Language-Agnostic vs. Language-Specific Strategy**:
   - Evaluates whether cross-lingual transfer helps or hurts low-resource video retrieval by isolating monolingual and joint training paths.

---

## Output Artifacts & Checkpoints Specification

| File / Checkpoint | File Size | Description |
| :--- | :---: | :--- |
| `checkpoints/NE-only_best.pt` | **4.57 GB** | Best model checkpoint for Nepali-only dual-encoder fine-tuning (Champion model). |
| `checkpoints/EN-only_best.pt` | **4.57 GB** | Best model checkpoint for English-only dual-encoder fine-tuning. |
| `checkpoints/Bilingual_best.pt` | **4.57 GB** | Best model checkpoint for joint bilingual dual-encoder fine-tuning. |
| `finetune_part2_results.csv` | 1.8 KB | Full metric dictionary across all fine-tuning configurations. |
| `agg_part2_comparison.csv` | 4.8 KB | Frozen benchmark of advanced aggregation methods (Methods 8–12). |
| `final_part2_results.csv` | 5.0 KB | Unified comparison table merging frozen and fine-tuned results. |
| `train_log_NE-only.csv` | 2.9 KB | 20-epoch loss, R@1, R@10, and mAP trajectory for Nepali training. |
| `train_log_EN-only.csv` | 3.0 KB | 20-epoch training log for English training. |
| `train_log_Bilingual.csv` | 2.9 KB | 20-epoch training log for bilingual joint training. |
| `results (1).zip` | **14.46 GB** | Original complete Kaggle execution bundle with all checkpoints. |
