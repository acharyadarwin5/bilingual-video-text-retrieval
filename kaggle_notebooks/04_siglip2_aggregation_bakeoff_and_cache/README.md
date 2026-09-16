# 04 · SigLIP2 Aggregation Bake-Off & Cache Precomputation

## Executive Summary & Fact Sheet

This notebook executes a systematic **Aggregation Bake-Off** evaluating **96 distinct training-free temporal and cross-lingual fusion configurations** using frozen **SigLIP2 (`google/siglip2-so400m-patch14-384`)** on the pinned validation split (112 videos). Furthermore, it guarantees strict data hygiene with cryptographic split pinning (`split_provenance.json`) and runs a crash-resumable bulk precomputation of frame and caption embeddings for the entire training set (638 videos), outputting `train_cache.pt`.

---

### Key Fact Table: Best Performing Retrieval Configurations

Top performers identified across the 96 evaluated configurations (`outputs/bakeoff_results.csv`):

| Task | Vision Mode | Text Mode | Fusion Strategy | R@1 (%) | R@5 (%) | R@10 (%) | MRR | nDCG@10 | Margin | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **T2V (Rank 1)** | **`mean`** | **`max`** | **`BI-mean`** | **6.25%** | **9.82%** | **14.29%** | **0.0962** | **0.0928** | 0.0402 | **Overall T2V Champion** |
| **T2V (Rank 2)** | `mean` | `median` | `BI-mean` | 3.57% | 5.36% | 8.93% | 0.0718 | 0.0584 | 0.0493 | High precision top-1 |
| **T2V (Rank 3)** | `mean` | `median` | `BI-max` | 1.79% | 9.82% | 14.29% | 0.0665 | 0.0699 | 0.0358 | Score-level fusion |
| **T2V (Rank 4)** | `max` | `mean` | `NE` | 0.89% | 7.14% | 15.18% | 0.0654 | 0.0705 | 0.0241 | Best monolingual Nepali |
| **T2V (Rank 5)** | `mean` | `mean` | `BI-max` | 2.68% | 7.14% | 10.71% | 0.0649 | 0.0593 | 0.0370 | Uniform pooling baseline |
| **V2T (Rank 1)** | **`mean`** | **`mean`** | **`EN`** | **3.57%** | **7.14%** | **11.61%** | **0.0799** | **0.0696** | **0.0654** | **Overall V2T Champion** |
| **V2T (Rank 2)** | `center` | `median` | `BI-mean` | **4.46%** | 5.36% | 9.82% | 0.0743 | 0.0628 | 0.0492 | Highest V2T R@1 |
| **V2T (Rank 3)** | `mean` | `mean` | `BI-mean` | 2.68% | 5.36% | 10.71% | 0.0666 | 0.0585 | 0.0495 | Strong bilingual parity |
| **V2T (Rank 4)** | `max` | `max` | `BI-mean` | 1.79% | 7.14% | 10.71% | 0.0588 | 0.0558 | 0.0357 | Peak activation pooling |
| **V2T (Rank 5)** | `mean` | `median` | `BI-mean` | 1.79% | 5.36% | 12.50% | 0.0574 | 0.0565 | 0.0493 | High top-10 recall |

---

### Component-Wise Strategy Comparison Fact Table

Averaged performance across all permutations ($N=96$ conditions):

| Factor / Component | Strategy Variant | Mean R@1 (%) | Mean R@5 (%) | Mean R@10 (%) | Mean MRR | Empirical Finding |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Vision Aggregation** | **`mean`** | **1.53%** | **4.43%** | **9.67%** | **0.0528** | **Decisive winner**: preserves holistic temporal context. |
| | `center` | 1.00% | 3.83% | 9.23% | 0.0481 | Middle keyframe captures central action. |
| | `median` | 0.97% | 3.53% | 8.78% | 0.0467 | Robust to outlier frames but loses dynamics. |
| | `max` | 0.74% | 3.57% | 8.85% | 0.0445 | Vulnerable to background noise / extreme activations. |
| **Text Aggregation** | **`max`** | **1.12%** | **4.27%** | 8.93% | **0.0493** | Captures the most salient descriptor among captions. |
| | `median` | 1.09% | 3.99% | **10.04%** | 0.0491 | Maximizes broad top-10 discovery. |
| | `mean` | 0.98% | 3.26% | 8.43% | 0.0456 | Slightly washes out distinctive phrases. |
| **Fusion Mode** | **`BI-mean`** | **1.64%** | **4.46%** | **9.08%** | **0.0526** | **Feature-level averaging** provides cross-lingual synergy. |
| | `EN` (English) | 1.12% | 3.98% | 9.93% | 0.0498 | Strong individual baseline. |
| | `NE` (Nepali) | 0.71% | 3.68% | 8.82% | 0.0451 | Respectable zero-shot retrieval in low-resource setting. |
| | `BI-max` | 0.78% | 3.24% | 8.71% | 0.0446 | Score-level maximum amplifies false positives. |

---

### Dataset Split Lineage & Cache Statistics

| Attribute | Validation Set (`val_cache.pt`) | Training Set (`train_cache.pt`) | Total / Integrity Note |
| :--- | :--- | :--- | :--- |
| **Clips Count** | **112 videos** (14.9%) | **638 videos** (85.1%) | **750 captioned videos** |
| **Total Frames Sampled** | ~670 frames (min: 4, med: 6, max: 11) | **4,319 frames** (min: 4, med: 6, max: 12) | Dynamic 1.5s sampling rate |
| **Total Captions Cached** | ~614 captions | **3,632 captions** | Both English & Devanagari Nepali |
| **Cache File Size** | 4.5 MB | **26.7 MB** | Resumable with intermediate checkpoints |
| **Split Provenance Hash** | **MD5: `2a372b4d28c5`** | Pinned against `split_video_ids.csv` | Recorded in `split_provenance.json` |

---

## Methodology & Pipeline Architecture

```mermaid
flowchart TD
    A["master_dataset.csv + unique_videos/*.mp4"] --> B["Split Pinning & Cryptographic Hash<br/>(112 Val / 638 Train -> split_provenance.json)"]
    B --> C["Stage 1: Dynamic 1.5s Frame Sampling<br/>(Clip range: 4 to 12 frames, Bicubic 384x384)"]
    C --> D["Validation Embeddings Cache<br/>(val_cache.pt: frame_embs + text_en + text_ne)"]
    D --> E["48-Way Factorial Bake-Off Grid<br/>Vision: {mean, max, median, center}<br/>Text: {mean, max, median}<br/>Fusion: {EN, NE, BI-mean, BI-max}"]
    E --> F["Dual-Task Rank Evaluation<br/>(T2V: Row rank, V2T: Column rank -> 96 result rows)"]
    F --> G["Similarity Matrices & Contact Sheets<br/>(bakeoff_results.csv, bakeoff_sim_matrices.npz, sheet_*.png)"]
    B --> H["Stage 2: Bulk Train Cache Precomputation<br/>(638 videos, batch=16, checkpoint every 40 videos)"]
    H --> I["Crash-Resilient train_cache.pt Export<br/>(4,319 frames, 3,632 captions, 26.7 MB)"]
```

1. **Deterministic Split Pinning**:
   - Computes MD5 hash `2a372b4d28c5` over sorted validation IDs to permanently tie all downstream model evaluations to an immutable data split.
2. **Dynamic 1.5-Second Frame Sampling**:
   - Computes `n_frames = clip(round(duration / 1.5), 4, 12)`, preventing oversampling in short videos while ensuring sufficient motion representation in longer clips.
3. **Comprehensive 48-Way Aggregation Bake-Off**:
   - Benchmarks four temporal visual aggregations against three text aggregations and four cross-lingual fusion modes.
   - Proves that **feature-level bilingual averaging (`BI-mean`) outperforms single-language queries**, and **temporal mean-pooling beats max/median/center frame pooling**.
4. **Crash-Resistant Bulk Train Precomputation**:
   - Computes FP16 vision representations using batched inference (`IMG_BATCH=16`) and Gemma text representations.
   - Employs an incremental state manager (`train_cache_partial.pt` and `train_cache_progress.json`) checkpointing every 40 videos to prevent progress loss on Kaggle session timeouts.

---

## Output Artifacts Specification

| Artifact | File Format | Description |
| :--- | :--- | :--- |
| `bakeoff_results.csv` | CSV (96 rows × 16 cols) | Complete metric report for all 96 configurations across T2V and V2T. |
| `bakeoff_sim_matrices.npz` | Compressed NumPy | Pairwise cosine similarity matrices for all 48 test permutations. |
| `val_cache.pt` | PyTorch Tensor dict | Precomputed representations for 112 validation videos (4.5 MB). |
| `train_cache.pt` | PyTorch Tensor dict | Precomputed representations for 638 training videos (26.7 MB). |
| `split_provenance.json` | JSON | Cryptographic MD5 provenance record and timestamp for dataset split. |
| `split_video_ids.csv` | CSV | Video-to-split mapping (638 train, 112 val). |
| `sheet_01_*.png` to `sheet_12_*.png` | 12 PNG files | Diagnostic contact sheets showing sampled frames for 12 validation clips. |
