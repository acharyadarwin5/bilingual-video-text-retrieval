# Comprehensive Experiment Results & Global Retrieval Leaderboard

## 1. Critical Audit: Metric Representation & Scaling Guide (Percentage vs. Decimal)

> [!CAUTION]
> **Direct Answer to Metric Units Question:**
> In the raw Kaggle outputs, **metric storage is NOT uniform across notebooks**. Some notebooks store metrics as **raw decimal fractions in $[0.0, 1.0]$**, while others multiplied by 100 during logging and stored them as **percentages in $[0.0, 100.0]$**.
> - If a CSV stores a decimal like `0.168254`, you **MUST MULTIPLY BY 100** to get `16.83%`.
> - If a CSV stores a value like `27.678571` (Notebook 05), it is **ALREADY A PERCENTAGE (27.68%)**; dividing by 100 yields the unit fraction, but do **NOT** multiply it by 100 again (which would erroneously give 2,768%).
> - **MRR, mAP, and nDCG@10** are consistently recorded as decimals in $[0.0, 1.0]$ across all notebooks.

### Per-Notebook Metric Representation Audit Table

| Notebook Directory | Primary Output CSV | R@1/5/10 Stored Format | Exact Code Implementation | Required Transformation to obtain % | Example Raw Value | Equivalent Percentage |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `03_siglip2_...` | `baseline_results.csv` | **Decimal $[0, 1]$** | `bucs['R@k'].append(...) -> np.mean(v)` | **Multiply by 100** | `0.000236` | **0.024%** (Full 4.2k gallery) |
| `04_siglip2_...` | `bakeoff_results.csv` | **Decimal $[0, 1]$** | `mrow(rk) -> float(np.mean(r < k))` | **Multiply by 100** | `0.062500` | **6.25%** (112 val videos) |
| `05_siglip2_...` | `stageA_leaderboard.csv` | **Percentage $[0, 100]$** | `rmetrics() -> 100 * np.mean(r < k)` | **ALREADY IN % (Divide by 100 for decimal)** | `21.824104` | **21.82%** |
| `05_siglip2_...` | `zero_shot_baseline_fixed.csv`| **Percentage $[0, 100]$** | `rmetrics() -> 100 * np.mean(r < k)` | **ALREADY IN % (Divide by 100 for decimal)** | `27.678571` | **27.68%** |
| `06_clip4clip_...` | *Cell Outputs* | **Percentage $[0, 100]$** | `calculate_metrics() -> np.mean(r <= k) * 100` | **ALREADY IN %** | `25.0` | **25.0%** (Dummy batch) |
| `07_distilbert_...` | *Cell Outputs* | **Percentage $[0, 100]$** | `print(f'Recall@1: {mean*100:.1f}%')` | **ALREADY IN %** | `2.0%` | **2.0%** |
| `08_multilingual_...`| *Cell Outputs* | **Percentage $[0, 100]$** | `compute_recall() -> correct * 100` | **ALREADY IN %** | `0.1%` | **0.1%** |
| `09_mclip_...` | *Cell Outputs* | **Percentage $[0, 100]$** | `print(f'R@1: {100*mean:.1f}%')` | **ALREADY IN %** | `73.2%` | **73.2%** (Evaluated on cache DB) |
| `10_siglip2_...` | `final_part2_results.csv` | **Decimal $[0, 1]$** | `_eval_retrieval() -> float(np.mean(v))` | **Multiply by 100** | `0.002120` | **0.212%** |
| `11_xclip_...` | `xclip_baseline.csv` | **Decimal $[0, 1]$** | `_eval_retrieval() -> float(np.mean(v))` | **Multiply by 100** | `0.136508` | **13.65%** |
| `11_xclip_...` | `xclip_cfct_en_only_lf0.2_results.csv`| **Decimal $[0, 1]$** | `_eval_retrieval() -> float(np.mean(v))` | **Multiply by 100** | `0.007937` | **0.794%** |
| `12_clip4clip_...` | `clip4clip_baseline.csv` | **Decimal $[0, 1]$** | `_eval_retrieval() -> float(np.mean(v))` | **Multiply by 100** | `0.168254` | **16.83%** |
| `12_clip4clip_...` | `clip4clip_meanP_en_only_results.csv`| **Decimal $[0, 1]$** | `_eval_retrieval() -> float(np.mean(v))` | **Multiply by 100** | `0.128571` | **12.86%** |

> [!NOTE]
> **Understanding Gallery Scopes & Discrepancies:**
> - **Full Dataset Baseline (Notebook 03):** Evaluated against all **4,246 caption fragments**. Random chance $R@1 = 1 / 4246 = 0.024\%$. Baseline $R@1 = 0.024\%$ represents 1 direct hit across the entire catalog.
> - **Standard Validation Split (Notebooks 04, 05, 10, 11, 12):** Evaluated on the held-out validation set (**112 unique videos** with multi-caption mapping). Random chance $R@1 = 1 / 112 = 0.89\%$.
> - **Fixed Baseline Evaluation (Notebook 05):** In Notebook 05, `zero_shot_baseline_fixed.csv` uses a corrected multi-caption ranking where any valid caption belonging to the target video counts as a success, yielding $R@1 = 27.68\%$.
> - **Training Cache Search (Notebook 09):** Evaluated as a feature retrieval test over the training cache, yielding $R@1 = 73.2\%$.

---

## 2. Global Champions Leaderboard (Best-of-Breed Models)

Summary of top-performing configurations evaluated under standard multi-video retrieval conditions:

| Category / Title | Model Family | Method / Aggregator | Task | Language | Unified R@1 | Unified R@5 | Unified R@10 | MRR | Source Notebook |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Zero-Shot Baseline (Overall English)** | SigLIP2 (SO400M/14-384) | `mean/mean (Fixed Eval)` | **T2V** | English (EN) | **27.68%** | 42.86% | 54.46% | **0.3637** | `05_siglip2_trainable_aggregation_and_lora_setup` |
| **Zero-Shot Baseline (Overall Nepali)** | CLIP4Clip-MeanP | `meanP (M-CLIP XLM-R)` | **V2T** | Nepali (NE) | **18.75%** | 30.36% | 37.50% | **0.2396** | `12_clip4clip_mclip_meanp_baseline_and_finetuning` |
| **Zero-Shot Baseline (Nepali T2V)** | CLIP4Clip-MeanP | `meanP (M-CLIP XLM-R)` | **T2V** | Nepali (NE) | **16.35%** | 32.22% | 39.52% | **0.2338** | `12_clip4clip_mclip_meanp_baseline_and_finetuning` |
| **Zero-Shot Baseline (Cross-Frame Video)** | X-CLIP (CFCT) | `CFCT Message-Passing` | **V2T** | English (EN) | **16.07%** | 27.68% | 38.39% | **0.2174** | `11_xclip_cfct_cross_frame_communication_transformer` |
| **Trainable Head (Stage A Champion)** | SigLIP2 (SO400M/14-384) | `attn_sigmoid (BCE)` | **T2V** | English (EN) | **21.82%** | 38.27% | 48.37% | **0.3144** | `05_siglip2_trainable_aggregation_and_lora_setup` |
| **Trainable Head (Bilingual Champion)** | SigLIP2 (SO400M/14-384) | `attn_infonce (InfoNCE)` | **T2V** | Bilingual (BI-mean) | **19.87%** | 36.64% | 46.09% | **0.2930** | `05_siglip2_trainable_aggregation_and_lora_setup` |
| **End-to-End Fine-Tuned (CLIP4Clip)** | CLIP4Clip-MeanP | `meanP (Epoch 3 FT)` | **V2T** | English (EN) | **13.39%** | 21.43% | 28.57% | **0.1693** | `12_clip4clip_mclip_meanp_baseline_and_finetuning` |
| **End-to-End Fine-Tuned (CLIP4Clip T2V)** | CLIP4Clip-MeanP | `meanP (Epoch 3 FT)` | **T2V** | English (EN) | **12.86%** | 27.78% | 35.40% | **0.1917** | `12_clip4clip_mclip_meanp_baseline_and_finetuning` |
| **Bake-Off Frozen Fusion Champion** | SigLIP2 (SO400M/14-384) | `mean/max (BI-mean)` | **T2V** | Bilingual (BI-mean) | **6.25%** | 9.82% | 14.29% | **0.0962** | `04_siglip2_aggregation_bakeoff_and_cache` |

---

## 3. Top Performers in Baseline (Zero-Shot / Frozen Backbones)

Rank-ordered by Mean Reciprocal Rank (MRR) across all non-fine-tuned configurations on the 112 validation videos:

| Rank | Model Family | Aggregation / Head | Task | Language / Fusion | Gallery Scope | Unified R@1 | Unified R@5 | Unified R@10 | MRR | mAP / Margin | Notebook |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **SigLIP2 (SO400M/14-384)** | `mean/mean` | **T2V** | EN | **27.68%** | 42.86% | 54.46% | **0.3637** | - | `5_SigLIP2 Stage A` |
| 2 | **SigLIP2 (SO400M/14-384)** | `mean/max` | **T2V** | EN | **25.00%** | 41.96% | 50.89% | **0.3497** | - | `5_SigLIP2 Stage A` |
| 3 | **SigLIP2 (SO400M/14-384)** | `max/mean` | **T2V** | EN | **23.21%** | 39.29% | 52.68% | **0.3315** | - | `5_SigLIP2 Stage A` |
| 4 | **SigLIP2 (SO400M/14-384)** | `mean/mean` | **T2V** | BI-mean | **24.11%** | 40.18% | 50.00% | **0.3227** | - | `5_SigLIP2 Stage A` |
| 5 | **SigLIP2 (SO400M/14-384)** | `max/mean` | **V2T** | BI-mean | **22.32%** | 41.96% | 47.32% | **0.3173** | - | `5_SigLIP2 Stage A` |
| 6 | **SigLIP2 (SO400M/14-384)** | `mean/mean` | **V2T** | BI-mean | **21.43%** | 41.07% | 49.11% | **0.3158** | - | `5_SigLIP2 Stage A` |
| 7 | **SigLIP2 (SO400M/14-384)** | `mean/max` | **T2V** | BI-mean | **21.43%** | 38.39% | 46.43% | **0.3090** | - | `5_SigLIP2 Stage A` |
| 8 | **SigLIP2 (SO400M/14-384)** | `mean/mean` | **V2T** | EN | **20.54%** | 36.61% | 47.32% | **0.3020** | - | `5_SigLIP2 Stage A` |
| 9 | **SigLIP2 (SO400M/14-384)** | `mean/max` | **V2T** | BI-mean | **21.43%** | 34.82% | 47.32% | **0.2921** | - | `5_SigLIP2 Stage A` |
| 10 | **SigLIP2 (SO400M/14-384)** | `max/mean` | **V2T** | EN | **18.75%** | 35.71% | 46.43% | **0.2900** | - | `5_SigLIP2 Stage A` |
| 11 | **SigLIP2 (SO400M/14-384)** | `mean/mean` | **T2V** | BI-max | **18.75%** | 38.39% | 50.00% | **0.2840** | - | `5_SigLIP2 Stage A` |
| 12 | **SigLIP2 (SO400M/14-384)** | `mean/mean` | **V2T** | BI-max | **16.96%** | 38.39% | 44.64% | **0.2815** | - | `5_SigLIP2 Stage A` |
| 13 | **SigLIP2 (SO400M/14-384)** | `max/mean` | **V2T** | BI-max | **17.86%** | 35.71% | 46.43% | **0.2806** | - | `5_SigLIP2 Stage A` |
| 14 | **SigLIP2 (SO400M/14-384)** | `mean/max` | **V2T** | EN | **17.86%** | 34.82% | 44.64% | **0.2763** | - | `5_SigLIP2 Stage A` |
| 15 | **SigLIP2 (SO400M/14-384)** | `max/mean` | **T2V** | BI-mean | **16.07%** | 37.50% | 46.43% | **0.2736** | - | `5_SigLIP2 Stage A` |

---

## 4. Top Performers in Fine-Tuned & Trainable Models

Includes Stage A parametric aggregation heads, LoRA adaptation, and end-to-end InfoNCE fine-tuning:

| Rank | Model Family | Stage | Aggregation / Method | Task | Language | Unified R@1 | Unified R@5 | Unified R@10 | MRR | Epoch | Notebook |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `frozen/mean/mean (-)` | **T2V** | EN | **21.82%** | 38.44% | 48.37% | **0.3149** | Ep 40 | `5_SigLIP2 Stage A` |
| 2 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_sigmoid (sigmoid)` | **T2V** | EN | **21.82%** | 38.27% | 48.37% | **0.3144** | Ep 40 | `5_SigLIP2 Stage A` |
| 3 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_infonce (infonce)` | **T2V** | EN | **21.66%** | 38.44% | 48.21% | **0.3137** | Ep 40 | `5_SigLIP2 Stage A` |
| 4 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_infonce (infonce)` | **T2V** | BI-mean | **19.87%** | 36.64% | 46.09% | **0.2930** | Ep 40 | `5_SigLIP2 Stage A` |
| 5 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `frozen/mean/mean (-)` | **T2V** | BI-mean | **19.38%** | 36.81% | 45.93% | **0.2903** | Ep 40 | `5_SigLIP2 Stage A` |
| 6 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_sigmoid (sigmoid)` | **T2V** | BI-mean | **19.38%** | 36.48% | 45.93% | **0.2897** | Ep 40 | `5_SigLIP2 Stage A` |
| 7 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_sigmoid (sigmoid)` | **V2T** | BI-mean | **20.54%** | 33.04% | 41.96% | **0.2714** | Ep 40 | `5_SigLIP2 Stage A` |
| 8 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `frozen/mean/mean (-)` | **V2T** | BI-mean | **19.64%** | 33.04% | 41.96% | **0.2664** | Ep 40 | `5_SigLIP2 Stage A` |
| 9 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_infonce (infonce)` | **V2T** | BI-mean | **19.64%** | 33.93% | 41.07% | **0.2663** | Ep 40 | `5_SigLIP2 Stage A` |
| 10 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_infonce (infonce)` | **V2T** | EN | **17.86%** | 29.46% | 33.04% | **0.2435** | Ep 40 | `5_SigLIP2 Stage A` |
| 11 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `frozen/mean/mean (-)` | **V2T** | EN | **17.86%** | 29.46% | 33.04% | **0.2433** | Ep 40 | `5_SigLIP2 Stage A` |
| 12 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_sigmoid (sigmoid)` | **V2T** | EN | **17.86%** | 29.46% | 33.04% | **0.2430** | Ep 40 | `5_SigLIP2 Stage A` |
| 13 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_infonce (infonce)` | **V2T** | NE | **14.29%** | 29.46% | 34.82% | **0.2148** | Ep 40 | `5_SigLIP2 Stage A` |
| 14 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `mha_infonce (infonce)` | **V2T** | EN | **16.07%** | 26.79% | 32.14% | **0.2136** | Ep 40 | `5_SigLIP2 Stage A` |
| 15 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_sigmoid (sigmoid)` | **V2T** | NE | **13.39%** | 30.36% | 34.82% | **0.2126** | Ep 40 | `5_SigLIP2 Stage A` |

---

## 5. Task-Specific Leaderboards: Text-to-Video (T2V) vs. Video-to-Text (V2T)

### 5.1 Top Performers: Text-to-Video (T2V)

| Rank | Model | Stage | Aggregator / Method | Language | Unified R@1 | Unified R@5 | Unified R@10 | MRR | Notebook |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/mean` | EN | **27.68%** | 42.86% | 54.46% | **0.3637** | `5` |
| 2 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/max` | EN | **25.00%** | 41.96% | 50.89% | **0.3497** | `5` |
| 3 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `max/mean` | EN | **23.21%** | 39.29% | 52.68% | **0.3315** | `5` |
| 4 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/mean` | BI-mean | **24.11%** | 40.18% | 50.00% | **0.3227** | `5` |
| 5 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `frozen/mean/mean (-)` | EN | **21.82%** | 38.44% | 48.37% | **0.3149** | `5` |
| 6 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_sigmoid (sigmoid)` | EN | **21.82%** | 38.27% | 48.37% | **0.3144** | `5` |
| 7 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_infonce (infonce)` | EN | **21.66%** | 38.44% | 48.21% | **0.3137** | `5` |
| 8 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/max` | BI-mean | **21.43%** | 38.39% | 46.43% | **0.3090** | `5` |
| 9 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_infonce (infonce)` | BI-mean | **19.87%** | 36.64% | 46.09% | **0.2930** | `5` |
| 10 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `frozen/mean/mean (-)` | BI-mean | **19.38%** | 36.81% | 45.93% | **0.2903** | `5` |

### 5.2 Top Performers: Video-to-Text (V2T)

| Rank | Model | Stage | Aggregator / Method | Language | Unified R@1 | Unified R@5 | Unified R@10 | MRR | Notebook |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `max/mean` | BI-mean | **22.32%** | 41.96% | 47.32% | **0.3173** | `5` |
| 2 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/mean` | BI-mean | **21.43%** | 41.07% | 49.11% | **0.3158** | `5` |
| 3 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/mean` | EN | **20.54%** | 36.61% | 47.32% | **0.3020** | `5` |
| 4 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/max` | BI-mean | **21.43%** | 34.82% | 47.32% | **0.2921** | `5` |
| 5 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `max/mean` | EN | **18.75%** | 35.71% | 46.43% | **0.2900** | `5` |
| 6 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/mean` | BI-max | **16.96%** | 38.39% | 44.64% | **0.2815** | `5` |
| 7 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `max/mean` | BI-max | **17.86%** | 35.71% | 46.43% | **0.2806** | `5` |
| 8 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/max` | EN | **17.86%** | 34.82% | 44.64% | **0.2763** | `5` |
| 9 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_sigmoid (sigmoid)` | BI-mean | **20.54%** | 33.04% | 41.96% | **0.2714** | `5` |
| 10 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `frozen/mean/mean (-)` | BI-mean | **19.64%** | 33.04% | 41.96% | **0.2664** | `5` |

---

## 6. Language-Specific Leaderboards: English (EN) vs. Nepali (NE) vs. Bilingual (BI)

### 6.1 Top English Retrieval Configurations (EN)

| Rank | Model | Stage | Method | Task | Unified R@1 | Unified R@5 | Unified R@10 | MRR | Notebook |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/mean` | **T2V** | **27.68%** | 42.86% | 54.46% | **0.3637** | `5` |
| 2 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/max` | **T2V** | **25.00%** | 41.96% | 50.89% | **0.3497** | `5` |
| 3 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `max/mean` | **T2V** | **23.21%** | 39.29% | 52.68% | **0.3315** | `5` |
| 4 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `frozen/mean/mean (-)` | **T2V** | **21.82%** | 38.44% | 48.37% | **0.3149** | `5` |
| 5 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_sigmoid (sigmoid)` | **T2V** | **21.82%** | 38.27% | 48.37% | **0.3144** | `5` |
| 6 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_infonce (infonce)` | **T2V** | **21.66%** | 38.44% | 48.21% | **0.3137** | `5` |
| 7 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/mean` | **V2T** | **20.54%** | 36.61% | 47.32% | **0.3020** | `5` |
| 8 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `max/mean` | **V2T** | **18.75%** | 35.71% | 46.43% | **0.2900** | `5` |

### 6.2 Top Nepali Retrieval Configurations (NE)

| Rank | Model | Stage | Method | Task | Unified R@1 | Unified R@5 | Unified R@10 | MRR | Notebook |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/mean` | **V2T** | **16.96%** | 33.93% | 41.96% | **0.2549** | `5` |
| 2 | **CLIP4Clip-MeanP** | Zero-Shot Baseline | `meanP (Mean Temporal Pooling)` | **V2T** | **18.75%** | 30.36% | 37.50% | **0.2396** | `12` |
| 3 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `max/mean` | **V2T** | **14.29%** | 30.36% | 41.96% | **0.2351** | `5` |
| 4 | **CLIP4Clip-MeanP** | Zero-Shot Baseline | `meanP (Mean Temporal Pooling)` | **T2V** | **16.35%** | 32.22% | 39.52% | **0.2338** | `12` |
| 5 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_infonce (infonce)` | **V2T** | **14.29%** | 29.46% | 34.82% | **0.2148** | `5` |
| 6 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_sigmoid (sigmoid)` | **V2T** | **13.39%** | 30.36% | 34.82% | **0.2126** | `5` |
| 7 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `frozen/mean/mean (-)` | **V2T** | **13.39%** | 29.46% | 34.82% | **0.2109** | `5` |
| 8 | **X-CLIP (CFCT)** | Zero-Shot Baseline | `CFCT (Message-Passing Transformer)` | **V2T** | **13.39%** | 27.68% | 34.82% | **0.1948** | `11` |

### 6.3 Top Bilingual Fusion Configurations (BI-mean & BI-max)

| Rank | Model | Stage | Method | Task | Fusion Mode | Unified R@1 | Unified R@5 | Unified R@10 | MRR | Notebook |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/mean` | **T2V** | BI-mean | **24.11%** | 40.18% | 50.00% | **0.3227** | `5` |
| 2 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `max/mean` | **V2T** | BI-mean | **22.32%** | 41.96% | 47.32% | **0.3173** | `5` |
| 3 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/mean` | **V2T** | BI-mean | **21.43%** | 41.07% | 49.11% | **0.3158** | `5` |
| 4 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/max` | **T2V** | BI-mean | **21.43%** | 38.39% | 46.43% | **0.3090** | `5` |
| 5 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_infonce (infonce)` | **T2V** | BI-mean | **19.87%** | 36.64% | 46.09% | **0.2930** | `5` |
| 6 | **SigLIP2 (SO400M/14-384)** | Zero-Shot Baseline (Fixed Eval) | `mean/max` | **V2T** | BI-mean | **21.43%** | 34.82% | 47.32% | **0.2921** | `5` |
| 7 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `frozen/mean/mean (-)` | **T2V** | BI-mean | **19.38%** | 36.81% | 45.93% | **0.2903** | `5` |
| 8 | **SigLIP2 (SO400M/14-384)** | Stage A Trainable Head | `attn_sigmoid (sigmoid)` | **T2V** | BI-mean | **19.38%** | 36.48% | 45.93% | **0.2897** | `5` |

---

## 7. Master Comprehensive Experiment Table (All Evaluated Configurations)

Complete catalog of all 277 experimental records extracted from raw CSV outputs and notebook cell states. All `R@K` metrics are standardized to **Unified Percentage (%)**, with raw CSV values and scaling types recorded for total reproducibility:

| NB | Model Family | Aggregator / Method | Stage | Task | Language | Gallery Scope | Unified R@1 | Unified R@5 | Unified R@10 | MRR | mAP | nDCG@10 | Raw CSV R@1 | Scale Type |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Per-caption frame` | Zero-Shot Baseline | **T2V** | EN | Per-caption frame | **0.02%** | 0.16% | 0.21% | 0.0007 | 0.0022 | 0.0010 | `0.0002355157795572` | decimal [0,1] (needs * 100) |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Per-caption frame` | Zero-Shot Baseline | **V2T** | EN | Per-caption frame | **0.00%** | 0.09% | 0.16% | 0.0005 | 0.0020 | 0.0008 | `0.0` | decimal [0,1] (needs * 100) |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Per-caption frame` | Zero-Shot Baseline | **T2V** | NE | Per-caption frame | **0.02%** | 0.16% | 0.28% | 0.0008 | 0.0022 | 0.0013 | `0.0002355157795572` | decimal [0,1] (needs * 100) |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Per-caption frame` | Zero-Shot Baseline | **V2T** | NE | Per-caption frame | **0.02%** | 0.14% | 0.21% | 0.0006 | 0.0020 | 0.0010 | `0.0002355157795572` | decimal [0,1] (needs * 100) |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Multi-frame` | Zero-Shot Baseline | **T2V** | EN | Multi-frame | **0.21%** | 0.80% | 1.60% | 0.0049 | 0.0107 | 0.0075 | `0.002119642016015` | decimal [0,1] (needs * 100) |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Multi-frame` | Zero-Shot Baseline | **V2T** | EN | Multi-frame | **0.00%** | 0.80% | 1.07% | 0.0031 | 0.0034 | 0.0017 | `0.0` | decimal [0,1] (needs * 100) |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Multi-frame` | Zero-Shot Baseline | **T2V** | NE | Multi-frame | **0.12%** | 0.85% | 1.81% | 0.0047 | 0.0103 | 0.0078 | `0.0011775788977861` | decimal [0,1] (needs * 100) |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Multi-frame` | Zero-Shot Baseline | **V2T** | NE | Multi-frame | **0.27%** | 0.40% | 0.93% | 0.0037 | 0.0034 | 0.0018 | `0.0026666666666666` | decimal [0,1] (needs * 100) |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Per-caption frame` | Zero-Shot Baseline | **T2V** | EN+NE | Per-caption frame | **0.05%** | 0.14% | 0.26% | 0.0009 | 0.0024 | 0.0013 | `0.0004710315591144` | decimal [0,1] (needs * 100) |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Per-caption frame` | Zero-Shot Baseline | **V2T** | EN+NE | Per-caption frame | **0.00%** | 0.09% | 0.16% | 0.0004 | 0.0010 | 0.0007 | `0.0` | decimal [0,1] (needs * 100) |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Multi-frame` | Zero-Shot Baseline | **T2V** | EN+NE | Multi-frame | **0.16%** | 0.75% | 1.65% | 0.0046 | 0.0104 | 0.0073 | `0.0016486104569006` | decimal [0,1] (needs * 100) |
| `3` | SigLIP2 (SO400M/14-384) | `Mean Pool (frozen) + Multi-frame` | Zero-Shot Baseline | **V2T** | EN+NE | Multi-frame | **0.13%** | 0.40% | 0.93% | 0.0030 | 0.0017 | 0.0016 | `0.0013333333333333` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **0.89%** | 1.79% | 7.14% | 0.0419 | 0.0419 | 0.0305 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **3.57%** | 7.14% | 11.61% | 0.0799 | 0.0799 | 0.0696 | `0.0357142857142857` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **0.89%** | 4.46% | 8.04% | 0.0471 | 0.0471 | 0.0399 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **0.00%** | 0.89% | 6.25% | 0.0309 | 0.0309 | 0.0213 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **0.00%** | 1.79% | 5.36% | 0.0299 | 0.0299 | 0.0185 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **2.68%** | 5.36% | 10.71% | 0.0666 | 0.0666 | 0.0585 | `0.0267857142857142` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **2.68%** | 7.14% | 10.71% | 0.0649 | 0.0649 | 0.0593 | `0.0267857142857142` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **0.89%** | 1.79% | 8.04% | 0.0413 | 0.0413 | 0.0328 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **2.68%** | 4.46% | 10.71% | 0.0638 | 0.0638 | 0.0561 | `0.0267857142857142` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **0.89%** | 7.14% | 15.18% | 0.0552 | 0.0552 | 0.0633 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **1.79%** | 5.36% | 11.61% | 0.0598 | 0.0598 | 0.0552 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **0.00%** | 2.68% | 4.46% | 0.0392 | 0.0392 | 0.0213 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **6.25%** | 9.82% | 14.29% | 0.0962 | 0.0962 | 0.0928 | `0.0625` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **1.79%** | 3.57% | 8.04% | 0.0521 | 0.0521 | 0.0427 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **0.89%** | 4.46% | 11.61% | 0.0546 | 0.0546 | 0.0515 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **0.00%** | 0.89% | 3.57% | 0.0284 | 0.0284 | 0.0121 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **1.79%** | 5.36% | 12.50% | 0.0577 | 0.0577 | 0.0580 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **0.00%** | 0.89% | 9.82% | 0.0357 | 0.0357 | 0.0330 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **0.89%** | 7.14% | 11.61% | 0.0527 | 0.0527 | 0.0524 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **0.00%** | 1.79% | 5.36% | 0.0297 | 0.0297 | 0.0177 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **3.57%** | 5.36% | 8.93% | 0.0718 | 0.0718 | 0.0584 | `0.0357142857142857` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **1.79%** | 5.36% | 12.50% | 0.0574 | 0.0574 | 0.0565 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **1.79%** | 9.82% | 14.29% | 0.0665 | 0.0665 | 0.0699 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `mean/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **0.89%** | 1.79% | 9.82% | 0.0443 | 0.0443 | 0.0384 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **0.00%** | 2.68% | 10.71% | 0.0416 | 0.0416 | 0.0401 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **2.68%** | 3.57% | 6.25% | 0.0545 | 0.0545 | 0.0404 | `0.0267857142857142` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **0.89%** | 7.14% | 15.18% | 0.0654 | 0.0654 | 0.0705 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **0.00%** | 0.89% | 5.36% | 0.0298 | 0.0298 | 0.0187 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **0.00%** | 2.68% | 6.25% | 0.0328 | 0.0328 | 0.0238 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **0.89%** | 2.68% | 6.25% | 0.0375 | 0.0375 | 0.0280 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **0.89%** | 3.57% | 10.71% | 0.0474 | 0.0474 | 0.0465 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **0.00%** | 1.79% | 4.46% | 0.0311 | 0.0311 | 0.0158 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **0.00%** | 3.57% | 9.82% | 0.0409 | 0.0409 | 0.0377 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **0.00%** | 4.46% | 5.36% | 0.0375 | 0.0375 | 0.0252 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **1.79%** | 4.46% | 8.93% | 0.0549 | 0.0549 | 0.0445 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **1.79%** | 3.57% | 7.14% | 0.0511 | 0.0511 | 0.0373 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **0.00%** | 4.46% | 9.82% | 0.0463 | 0.0463 | 0.0395 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **1.79%** | 7.14% | 10.71% | 0.0588 | 0.0588 | 0.0558 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **0.89%** | 2.68% | 7.14% | 0.0421 | 0.0421 | 0.0303 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **0.00%** | 2.68% | 8.93% | 0.0339 | 0.0339 | 0.0306 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **0.00%** | 1.79% | 9.82% | 0.0380 | 0.0380 | 0.0342 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **0.89%** | 3.57% | 9.82% | 0.0454 | 0.0454 | 0.0407 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **0.89%** | 5.36% | 13.39% | 0.0538 | 0.0538 | 0.0574 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **0.89%** | 2.68% | 12.50% | 0.0436 | 0.0436 | 0.0459 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **0.89%** | 2.68% | 8.04% | 0.0395 | 0.0395 | 0.0337 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **0.00%** | 4.46% | 6.25% | 0.0385 | 0.0385 | 0.0269 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **1.79%** | 5.36% | 10.71% | 0.0568 | 0.0568 | 0.0535 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `max/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **0.89%** | 1.79% | 8.93% | 0.0463 | 0.0463 | 0.0370 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **1.79%** | 3.57% | 10.71% | 0.0511 | 0.0511 | 0.0475 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **1.79%** | 3.57% | 8.04% | 0.0508 | 0.0508 | 0.0406 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **0.00%** | 2.68% | 8.04% | 0.0375 | 0.0375 | 0.0296 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **0.00%** | 0.89% | 4.46% | 0.0305 | 0.0305 | 0.0171 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **0.89%** | 2.68% | 8.04% | 0.0409 | 0.0409 | 0.0343 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **0.89%** | 3.57% | 8.04% | 0.0454 | 0.0454 | 0.0351 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **0.00%** | 1.79% | 6.25% | 0.0368 | 0.0368 | 0.0256 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **0.89%** | 1.79% | 5.36% | 0.0370 | 0.0370 | 0.0231 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **0.89%** | 3.57% | 8.04% | 0.0456 | 0.0456 | 0.0353 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **1.79%** | 5.36% | 10.71% | 0.0564 | 0.0564 | 0.0524 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **0.00%** | 6.25% | 14.29% | 0.0530 | 0.0530 | 0.0560 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **0.89%** | 0.89% | 1.79% | 0.0354 | 0.0354 | 0.0117 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **1.79%** | 3.57% | 8.04% | 0.0555 | 0.0555 | 0.0422 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **1.79%** | 5.36% | 8.93% | 0.0521 | 0.0521 | 0.0448 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **0.00%** | 7.14% | 16.96% | 0.0573 | 0.0573 | 0.0657 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **0.00%** | 0.89% | 2.68% | 0.0316 | 0.0316 | 0.0109 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **0.89%** | 1.79% | 4.46% | 0.0364 | 0.0364 | 0.0219 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **0.89%** | 5.36% | 11.61% | 0.0560 | 0.0560 | 0.0504 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **1.79%** | 5.36% | 15.18% | 0.0624 | 0.0624 | 0.0654 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **0.89%** | 1.79% | 6.25% | 0.0368 | 0.0368 | 0.0265 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **0.89%** | 5.36% | 10.71% | 0.0533 | 0.0533 | 0.0468 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **1.79%** | 4.46% | 9.82% | 0.0556 | 0.0556 | 0.0483 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **0.89%** | 3.57% | 11.61% | 0.0504 | 0.0504 | 0.0493 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `median/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **1.79%** | 3.57% | 10.71% | 0.0534 | 0.0534 | 0.0489 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **0.89%** | 3.57% | 8.93% | 0.0446 | 0.0446 | 0.0395 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **0.00%** | 6.25% | 14.29% | 0.0538 | 0.0538 | 0.0562 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **0.89%** | 5.36% | 9.82% | 0.0532 | 0.0532 | 0.0463 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **0.00%** | 0.00% | 5.36% | 0.0289 | 0.0289 | 0.0171 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **1.79%** | 3.57% | 8.04% | 0.0558 | 0.0558 | 0.0440 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **1.79%** | 4.46% | 10.71% | 0.0564 | 0.0564 | 0.0526 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/mean` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **1.79%** | 3.57% | 8.93% | 0.0496 | 0.0496 | 0.0435 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/mean` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **0.89%** | 1.79% | 11.61% | 0.0460 | 0.0460 | 0.0435 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **2.68%** | 3.57% | 10.71% | 0.0632 | 0.0632 | 0.0552 | `0.0267857142857142` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **0.89%** | 6.25% | 14.29% | 0.0562 | 0.0562 | 0.0608 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **0.89%** | 5.36% | 7.14% | 0.0462 | 0.0462 | 0.0372 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **1.79%** | 5.36% | 8.93% | 0.0571 | 0.0571 | 0.0454 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **1.79%** | 4.46% | 8.93% | 0.0504 | 0.0504 | 0.0434 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **0.00%** | 2.68% | 8.04% | 0.0372 | 0.0372 | 0.0311 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/max` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **0.00%** | 3.57% | 7.14% | 0.0354 | 0.0354 | 0.0281 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/max` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **0.00%** | 0.89% | 1.79% | 0.0304 | 0.0304 | 0.0065 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | EN | 112 Val Videos | **0.00%** | 3.57% | 8.04% | 0.0364 | 0.0364 | 0.0296 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | EN | 112 Val Videos | **0.89%** | 2.68% | 9.82% | 0.0521 | 0.0521 | 0.0417 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | NE | 112 Val Videos | **0.00%** | 7.14% | 10.71% | 0.0495 | 0.0495 | 0.0488 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | NE | 112 Val Videos | **0.00%** | 0.89% | 9.82% | 0.0348 | 0.0348 | 0.0326 | `0.0` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-mean | 112 Val Videos | **1.79%** | 6.25% | 11.61% | 0.0578 | 0.0578 | 0.0555 | `0.0178571428571428` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-mean | 112 Val Videos | **4.46%** | 5.36% | 9.82% | 0.0743 | 0.0743 | 0.0628 | `0.0446428571428571` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/median` | Zero-Shot Baseline (Bakeoff) | **T2V** | BI-max | 112 Val Videos | **0.89%** | 5.36% | 8.93% | 0.0502 | 0.0502 | 0.0449 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `4` | SigLIP2 (SO400M/14-384) | `center/median` | Zero-Shot Baseline (Bakeoff) | **V2T** | BI-max | 112 Val Videos | **0.00%** | 0.00% | 8.04% | 0.0340 | 0.0340 | 0.0252 | `0.0` | decimal [0,1] (needs * 100) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | EN | 112 Videos | **27.68%** | 42.86% | 54.46% | 0.3637 | - | - | `27.67857142857143` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | EN | 112 Videos | **20.54%** | 36.61% | 47.32% | 0.3020 | - | - | `20.535714285714285` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | NE | 112 Videos | **8.04%** | 22.32% | 33.93% | 0.1664 | - | - | `8.035714285714286` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | NE | 112 Videos | **16.96%** | 33.93% | 41.96% | 0.2549 | - | - | `16.964285714285715` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-mean | 112 Videos | **24.11%** | 40.18% | 50.00% | 0.3227 | - | - | `24.107142857142858` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-mean | 112 Videos | **21.43%** | 41.07% | 49.11% | 0.3158 | - | - | `21.428571428571427` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-max | 112 Videos | **18.75%** | 38.39% | 50.00% | 0.2840 | - | - | `18.75` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-max | 112 Videos | **16.96%** | 38.39% | 44.64% | 0.2815 | - | - | `16.964285714285715` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | EN | 112 Videos | **25.00%** | 41.96% | 50.89% | 0.3497 | - | - | `25.0` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | EN | 112 Videos | **17.86%** | 34.82% | 44.64% | 0.2763 | - | - | `17.857142857142858` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | NE | 112 Videos | **8.04%** | 19.64% | 34.82% | 0.1594 | - | - | `8.035714285714286` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | NE | 112 Videos | **8.93%** | 25.00% | 34.82% | 0.1820 | - | - | `8.928571428571429` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-mean | 112 Videos | **21.43%** | 38.39% | 46.43% | 0.3090 | - | - | `21.428571428571427` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-mean | 112 Videos | **21.43%** | 34.82% | 47.32% | 0.2921 | - | - | `21.428571428571427` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-max | 112 Videos | **16.96%** | 26.79% | 41.96% | 0.2423 | - | - | `16.964285714285715` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-max | 112 Videos | **16.96%** | 29.46% | 39.29% | 0.2514 | - | - | `16.964285714285715` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | EN | 112 Videos | **23.21%** | 39.29% | 52.68% | 0.3315 | - | - | `23.214285714285715` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | EN | 112 Videos | **18.75%** | 35.71% | 46.43% | 0.2900 | - | - | `18.75` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | NE | 112 Videos | **7.14%** | 20.54% | 28.57% | 0.1516 | - | - | `7.142857142857142` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | NE | 112 Videos | **14.29%** | 30.36% | 41.96% | 0.2351 | - | - | `14.285714285714285` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-mean | 112 Videos | **16.07%** | 37.50% | 46.43% | 0.2736 | - | - | `16.071428571428573` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-mean | 112 Videos | **22.32%** | 41.96% | 47.32% | 0.3173 | - | - | `22.321428571428573` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-max | 112 Videos | **14.29%** | 33.93% | 44.64% | 0.2473 | - | - | `14.285714285714285` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-max | 112 Videos | **17.86%** | 35.71% | 46.43% | 0.2806 | - | - | `17.857142857142858` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | EN | 112 Videos | **5.36%** | 14.29% | 24.11% | 0.1175 | - | - | `5.357142857142857` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | EN | 112 Videos | **16.07%** | 29.46% | 41.07% | 0.2443 | - | - | `16.071428571428573` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | NE | 112 Videos | **1.79%** | 8.04% | 15.18% | 0.0719 | - | - | `1.7857142857142856` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | NE | 112 Videos | **7.14%** | 19.64% | 31.25% | 0.1571 | - | - | `7.142857142857142` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-mean | 112 Videos | **2.68%** | 12.50% | 21.43% | 0.0915 | - | - | `2.6785714285714284` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-mean | 112 Videos | **13.39%** | 28.57% | 39.29% | 0.2198 | - | - | `13.392857142857142` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-max | 112 Videos | **2.68%** | 15.18% | 22.32% | 0.0986 | - | - | `2.6785714285714284` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-max | 112 Videos | **16.07%** | 27.68% | 41.96% | 0.2392 | - | - | `16.071428571428573` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | EN | 638 Videos | **18.18%** | 30.25% | 35.42% | 0.2400 | - | - | `18.181818181818183` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | EN | 638 Videos | **12.23%** | 22.57% | 27.12% | 0.1780 | - | - | `12.225705329153604` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | NE | 638 Videos | **4.39%** | 12.54% | 15.52% | 0.0893 | - | - | `4.38871473354232` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | NE | 638 Videos | **7.68%** | 16.93% | 21.32% | 0.1270 | - | - | `7.6802507836990594` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-mean | 638 Videos | **13.64%** | 25.24% | 30.56% | 0.1974 | - | - | `13.636363636363637` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-mean | 638 Videos | **14.89%** | 24.29% | 28.84% | 0.2000 | - | - | `14.890282131661442` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-max | 638 Videos | **11.13%** | 21.94% | 26.33% | 0.1656 | - | - | `11.128526645768025` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-max | 638 Videos | **12.38%** | 22.26% | 27.90% | 0.1789 | - | - | `12.38244514106583` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | EN | 638 Videos | **17.55%** | 28.84% | 33.70% | 0.2315 | - | - | `17.55485893416928` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | EN | 638 Videos | **8.15%** | 17.87% | 23.20% | 0.1335 | - | - | `8.150470219435736` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | NE | 638 Videos | **3.76%** | 10.82% | 14.42% | 0.0795 | - | - | `3.761755485893417` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | NE | 638 Videos | **5.17%** | 11.60% | 16.46% | 0.0951 | - | - | `5.172413793103448` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-mean | 638 Videos | **12.54%** | 23.98% | 29.78% | 0.1859 | - | - | `12.539184952978054` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-mean | 638 Videos | **9.72%** | 18.97% | 24.92% | 0.1508 | - | - | `9.717868338557992` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-max | 638 Videos | **7.37%** | 16.61% | 20.69% | 0.1238 | - | - | `7.366771159874608` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mean/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-max | 638 Videos | **7.37%** | 15.83% | 20.69% | 0.1221 | - | - | `7.366771159874608` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | EN | 638 Videos | **16.14%** | 26.49% | 31.82% | 0.2157 | - | - | `16.144200626959247` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | EN | 638 Videos | **12.70%** | 21.63% | 26.33% | 0.1763 | - | - | `12.695924764890282` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | NE | 638 Videos | **4.08%** | 10.50% | 14.26% | 0.0761 | - | - | `4.075235109717868` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | NE | 638 Videos | **6.74%** | 15.67% | 20.38% | 0.1178 | - | - | `6.739811912225706` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-mean | 638 Videos | **11.76%** | 22.26% | 26.02% | 0.1718 | - | - | `11.755485893416928` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-mean | 638 Videos | **13.95%** | 24.29% | 28.68% | 0.1927 | - | - | `13.94984326018809` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-max | 638 Videos | **9.56%** | 17.40% | 23.04% | 0.1414 | - | - | `9.561128526645769` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/mean` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-max | 638 Videos | **13.01%** | 21.16% | 26.49% | 0.1763 | - | - | `13.009404388714737` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | EN | 638 Videos | **2.19%** | 5.80% | 8.46% | 0.0479 | - | - | `2.19435736677116` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | EN | 638 Videos | **9.72%** | 17.55% | 21.47% | 0.1408 | - | - | `9.717868338557992` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | NE | 638 Videos | **1.41%** | 3.61% | 5.49% | 0.0317 | - | - | `1.4106583072100314` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | NE | 638 Videos | **4.55%** | 10.82% | 15.67% | 0.0844 | - | - | `4.545454545454546` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-mean | 638 Videos | **2.04%** | 4.70% | 6.74% | 0.0422 | - | - | `2.037617554858934` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-mean | 638 Videos | **9.72%** | 16.61% | 20.69% | 0.1398 | - | - | `9.717868338557992` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **T2V** | BI-max | 638 Videos | **2.04%** | 5.17% | 7.68% | 0.0443 | - | - | `2.037617554858934` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `max/max` | Zero-Shot Baseline (Fixed Eval) | **V2T** | BI-max | 638 Videos | **9.56%** | 17.08% | 21.63% | 0.1383 | - | - | `9.561128526645769` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `frozen/mean/mean (-)` | Stage A Trainable Head | **T2V** | EN | 112 Val Videos | **21.82%** | 38.44% | 48.37% | 0.3149 | - | - | `21.824104234527688` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `frozen/mean/mean (-)` | Stage A Trainable Head | **V2T** | EN | 112 Val Videos | **17.86%** | 29.46% | 33.04% | 0.2433 | - | - | `17.857142857142858` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `frozen/mean/mean (-)` | Stage A Trainable Head | **T2V** | NE | 112 Val Videos | **6.84%** | 19.71% | 30.29% | 0.1484 | - | - | `6.840390879478828` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `frozen/mean/mean (-)` | Stage A Trainable Head | **V2T** | NE | 112 Val Videos | **13.39%** | 29.46% | 34.82% | 0.2109 | - | - | `13.392857142857142` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `frozen/mean/mean (-)` | Stage A Trainable Head | **T2V** | BI-mean | 112 Val Videos | **19.38%** | 36.81% | 45.93% | 0.2903 | - | - | `19.38110749185668` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `frozen/mean/mean (-)` | Stage A Trainable Head | **V2T** | BI-mean | 112 Val Videos | **19.64%** | 33.04% | 41.96% | 0.2664 | - | - | `19.642857142857142` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | EN | 112 Val Videos | **21.82%** | 38.27% | 48.37% | 0.3144 | - | - | `21.824104234527688` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | EN | 112 Val Videos | **17.86%** | 29.46% | 33.04% | 0.2430 | - | - | `17.857142857142858` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | NE | 112 Val Videos | **6.84%** | 19.54% | 30.29% | 0.1483 | - | - | `6.840390879478828` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | NE | 112 Val Videos | **13.39%** | 30.36% | 34.82% | 0.2126 | - | - | `13.392857142857142` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | BI-mean | 112 Val Videos | **19.38%** | 36.48% | 45.93% | 0.2897 | - | - | `19.38110749185668` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | BI-mean | 112 Val Videos | **20.54%** | 33.04% | 41.96% | 0.2714 | - | - | `20.535714285714285` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_infonce (infonce)` | Stage A Trainable Head | **T2V** | EN | 112 Val Videos | **21.66%** | 38.44% | 48.21% | 0.3137 | - | - | `21.661237785016286` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_infonce (infonce)` | Stage A Trainable Head | **V2T** | EN | 112 Val Videos | **17.86%** | 29.46% | 33.04% | 0.2435 | - | - | `17.857142857142858` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_infonce (infonce)` | Stage A Trainable Head | **T2V** | NE | 112 Val Videos | **6.84%** | 20.36% | 30.46% | 0.1490 | - | - | `6.840390879478828` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_infonce (infonce)` | Stage A Trainable Head | **V2T** | NE | 112 Val Videos | **14.29%** | 29.46% | 34.82% | 0.2148 | - | - | `14.285714285714285` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_infonce (infonce)` | Stage A Trainable Head | **T2V** | BI-mean | 112 Val Videos | **19.87%** | 36.64% | 46.09% | 0.2930 | - | - | `19.86970684039088` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `attn_infonce (infonce)` | Stage A Trainable Head | **V2T** | BI-mean | 112 Val Videos | **19.64%** | 33.93% | 41.07% | 0.2663 | - | - | `19.642857142857142` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | EN | 112 Val Videos | **1.30%** | 9.93% | 20.20% | 0.0853 | - | - | `1.3029315960912051` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | EN | 112 Val Videos | **0.89%** | 4.46% | 8.93% | 0.0397 | - | - | `0.8928571428571428` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | NE | 112 Val Videos | **1.47%** | 7.82% | 14.33% | 0.0724 | - | - | `1.4657980456026058` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | NE | 112 Val Videos | **0.89%** | 5.36% | 8.04% | 0.0417 | - | - | `0.8928571428571428` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | BI-mean | 112 Val Videos | **1.63%** | 10.75% | 18.73% | 0.0886 | - | - | `1.6286644951140066` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | BI-mean | 112 Val Videos | **0.89%** | 4.46% | 8.04% | 0.0395 | - | - | `0.8928571428571428` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_infonce (infonce)` | Stage A Trainable Head | **T2V** | EN | 112 Val Videos | **7.82%** | 24.43% | 37.62% | 0.1738 | - | - | `7.81758957654723` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_infonce (infonce)` | Stage A Trainable Head | **V2T** | EN | 112 Val Videos | **16.07%** | 26.79% | 32.14% | 0.2136 | - | - | `16.071428571428573` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_infonce (infonce)` | Stage A Trainable Head | **T2V** | NE | 112 Val Videos | **6.19%** | 15.64% | 25.41% | 0.1301 | - | - | `6.188925081433225` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_infonce (infonce)` | Stage A Trainable Head | **V2T** | NE | 112 Val Videos | **8.93%** | 19.64% | 29.46% | 0.1592 | - | - | `8.928571428571429` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_infonce (infonce)` | Stage A Trainable Head | **T2V** | BI-mean | 112 Val Videos | **8.79%** | 23.62% | 37.46% | 0.1794 | - | - | `8.794788273615636` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `mha_infonce (infonce)` | Stage A Trainable Head | **V2T** | BI-mean | 112 Val Videos | **11.61%** | 26.79% | 33.04% | 0.1911 | - | - | `11.607142857142858` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | EN | 112 Val Videos | **1.14%** | 5.70% | 11.73% | 0.0568 | - | - | `1.1400651465798046` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | EN | 112 Val Videos | **0.89%** | 1.79% | 7.14% | 0.0315 | - | - | `0.8928571428571428` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | NE | 112 Val Videos | **1.14%** | 6.51% | 11.24% | 0.0584 | - | - | `1.1400651465798046` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | NE | 112 Val Videos | **0.89%** | 3.57% | 7.14% | 0.0357 | - | - | `0.8928571428571428` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | BI-mean | 112 Val Videos | **1.79%** | 4.72% | 10.75% | 0.0599 | - | - | `1.7915309446254073` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | BI-mean | 112 Val Videos | **0.89%** | 2.68% | 6.25% | 0.0312 | - | - | `0.8928571428571428` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_infonce (infonce)` | Stage A Trainable Head | **T2V** | EN | 112 Val Videos | **9.45%** | 24.43% | 37.79% | 0.1835 | - | - | `9.446254071661238` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_infonce (infonce)` | Stage A Trainable Head | **V2T** | EN | 112 Val Videos | **12.50%** | 27.68% | 33.93% | 0.1997 | - | - | `12.5` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_infonce (infonce)` | Stage A Trainable Head | **T2V** | NE | 112 Val Videos | **6.03%** | 17.92% | 28.66% | 0.1377 | - | - | `6.026058631921824` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_infonce (infonce)` | Stage A Trainable Head | **V2T** | NE | 112 Val Videos | **9.82%** | 25.00% | 35.71% | 0.1788 | - | - | `9.821428571428571` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_infonce (infonce)` | Stage A Trainable Head | **T2V** | BI-mean | 112 Val Videos | **10.10%** | 25.41% | 39.25% | 0.1892 | - | - | `10.09771986970684` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `conv_infonce (infonce)` | Stage A Trainable Head | **V2T** | BI-mean | 112 Val Videos | **11.61%** | 27.68% | 34.82% | 0.1944 | - | - | `11.607142857142858` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | EN | 112 Val Videos | **3.58%** | 11.73% | 22.48% | 0.1055 | - | - | `3.5830618892508146` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | EN | 112 Val Videos | **0.89%** | 4.46% | 6.25% | 0.0373 | - | - | `0.8928571428571428` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | NE | 112 Val Videos | **1.79%** | 9.77% | 16.94% | 0.0780 | - | - | `1.7915309446254073` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | NE | 112 Val Videos | **0.89%** | 4.46% | 8.93% | 0.0409 | - | - | `0.8928571428571428` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_sigmoid (sigmoid)` | Stage A Trainable Head | **T2V** | BI-mean | 112 Val Videos | **3.75%** | 12.87% | 23.29% | 0.1071 | - | - | `3.7459283387622153` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_sigmoid (sigmoid)` | Stage A Trainable Head | **V2T** | BI-mean | 112 Val Videos | **0.89%** | 5.36% | 7.14% | 0.0387 | - | - | `0.8928571428571428` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_infonce (infonce)` | Stage A Trainable Head | **T2V** | EN | 112 Val Videos | **6.51%** | 21.66% | 36.81% | 0.1606 | - | - | `6.514657980456026` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_infonce (infonce)` | Stage A Trainable Head | **V2T** | EN | 112 Val Videos | **4.46%** | 14.29% | 26.79% | 0.1184 | - | - | `4.464285714285714` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_infonce (infonce)` | Stage A Trainable Head | **T2V** | NE | 112 Val Videos | **3.91%** | 12.54% | 25.73% | 0.1065 | - | - | `3.908794788273615` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_infonce (infonce)` | Stage A Trainable Head | **V2T** | NE | 112 Val Videos | **10.71%** | 21.43% | 29.46% | 0.1631 | - | - | `10.714285714285714` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_infonce (infonce)` | Stage A Trainable Head | **T2V** | BI-mean | 112 Val Videos | **6.03%** | 20.68% | 35.18% | 0.1505 | - | - | `6.026058631921824` | percentage [0,100] (already %) |
| `5` | SigLIP2 (SO400M/14-384) | `trans_infonce (infonce)` | Stage A Trainable Head | **V2T** | BI-mean | 112 Val Videos | **9.82%** | 22.32% | 29.46% | 0.1672 | - | - | `9.821428571428571` | percentage [0,100] (already %) |
| `6` | CLIP4Clip Prototype | `meanP (Dummy 4-sample)` | Prototype / Unit Test | **T2V / V2T** | Multilingual | 4 Dummy Samples | **25.00%** | 100.00% | 100.00% | 0.5208 | - | - | `25.0` | percentage [0,100] (already %) |
| `7` | DistilBERT-CLIP | `Transformer Encoder Temporal Pooling` | Prototype Baseline | **T2V** | Multilingual | Subset Pool | **2.00%** | 7.00% | 15.00% | 0.0670 | - | - | `2.0` | percentage [0,100] (already %) |
| `8` | Multilingual CLIP4Clip Simple | `Trained Projection Head` | Trained Head (Epoch 300) | **T2V** | Multilingual | 75 Val Videos (415 captions) | **0.00%** | 0.90% | 1.10% | - | - | - | `0.0` | percentage [0,100] (already %) |
| `8` | Multilingual CLIP4Clip Simple | `Trained Projection Head` | Trained Head (Epoch 300) | **V2T** | Multilingual | 75 Val Videos (415 captions) | **0.10%** | 0.20% | 0.70% | - | - | - | `0.1` | percentage [0,100] (already %) |
| `9` | M-CLIP + Temporal Transformer | `4-layer Temporal Transformer (512->1024)` | Trained Temporal Mapper | **T2V** | Nepali (NE) | Training Feature Cache DB | **73.20%** | 82.80% | - | 1.0000 | - | - | `73.2` | percentage [0,100] (already %) |
| `10` | SigLIP2 (SO400M/14-384) | `PromptSwitch` | frozen | **T2V** | EN | 112 Val Videos | **0.21%** | 0.80% | 1.60% | 0.0049 | 0.0107 | 0.0075 | `0.002119642016015` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `PromptSwitch` | frozen | **V2T** | EN | 112 Val Videos | **0.00%** | 0.80% | 1.07% | 0.0031 | 0.0034 | 0.0017 | `0.0` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `PromptSwitch` | frozen | **T2V** | NE | 112 Val Videos | **0.12%** | 0.85% | 1.79% | 0.0047 | 0.0103 | 0.0077 | `0.0011775788977861` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `PromptSwitch` | frozen | **V2T** | NE | 112 Val Videos | **0.27%** | 0.40% | 0.93% | 0.0037 | 0.0034 | 0.0018 | `0.0026666666666666` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `TempMe` | frozen | **T2V** | EN | 112 Val Videos | **0.19%** | 0.61% | 1.20% | 0.0041 | 0.0102 | 0.0059 | `0.0018841262364578` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `TempMe` | frozen | **V2T** | EN | 112 Val Videos | **0.27%** | 1.07% | 1.60% | 0.0064 | 0.0040 | 0.0029 | `0.0026666666666666` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `TempMe` | frozen | **T2V** | NE | 112 Val Videos | **0.09%** | 0.64% | 1.48% | 0.0037 | 0.0093 | 0.0062 | `0.0009420631182289` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `TempMe` | frozen | **V2T** | NE | 112 Val Videos | **0.27%** | 0.40% | 0.67% | 0.0037 | 0.0033 | 0.0013 | `0.0026666666666666` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Saliency-Weighted` | frozen | **T2V** | EN | 112 Val Videos | **0.16%** | 0.78% | 1.39% | 0.0046 | 0.0105 | 0.0067 | `0.0016486104569006` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Saliency-Weighted` | frozen | **V2T** | EN | 112 Val Videos | **0.13%** | 0.53% | 1.20% | 0.0035 | 0.0034 | 0.0018 | `0.0013333333333333` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Saliency-Weighted` | frozen | **T2V** | NE | 112 Val Videos | **0.14%** | 0.94% | 1.84% | 0.0048 | 0.0103 | 0.0079 | `0.0014130946773433` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Saliency-Weighted` | frozen | **V2T** | NE | 112 Val Videos | **0.13%** | 0.40% | 0.80% | 0.0025 | 0.0031 | 0.0012 | `0.0013333333333333` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Hierarchical` | frozen | **T2V** | EN | 112 Val Videos | **0.21%** | 0.80% | 1.60% | 0.0049 | 0.0107 | 0.0075 | `0.002119642016015` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Hierarchical` | frozen | **V2T** | EN | 112 Val Videos | **0.00%** | 0.80% | 1.07% | 0.0031 | 0.0034 | 0.0017 | `0.0` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Hierarchical` | frozen | **T2V** | NE | 112 Val Videos | **0.12%** | 0.85% | 1.81% | 0.0047 | 0.0103 | 0.0078 | `0.0011775788977861` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Hierarchical` | frozen | **V2T** | NE | 112 Val Videos | **0.27%** | 0.40% | 0.93% | 0.0037 | 0.0034 | 0.0018 | `0.0026666666666666` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Video-ColBERT` | frozen | **T2V** | EN | 112 Val Videos | **0.07%** | 0.64% | 1.55% | 0.0037 | 0.0093 | 0.0064 | `0.0007065473386716` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Video-ColBERT` | frozen | **V2T** | EN | 112 Val Videos | **0.00%** | 0.40% | 0.93% | 0.0018 | 0.0030 | 0.0012 | `0.0` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Video-ColBERT` | frozen | **T2V** | NE | 112 Val Videos | **0.14%** | 0.61% | 1.39% | 0.0040 | 0.0093 | 0.0062 | `0.0014130946773433` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Video-ColBERT` | frozen | **V2T** | NE | 112 Val Videos | **0.13%** | 0.80% | 1.20% | 0.0042 | 0.0035 | 0.0021 | `0.0013333333333333` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Motion-Transf` | frozen | **T2V** | EN | 112 Val Videos | **0.21%** | 0.71% | 1.39% | 0.0046 | 0.0106 | 0.0067 | `0.002119642016015` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Motion-Transf` | frozen | **V2T** | EN | 112 Val Videos | **0.00%** | 0.53% | 1.20% | 0.0029 | 0.0035 | 0.0017 | `0.0` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Motion-Transf` | frozen | **T2V** | NE | 112 Val Videos | **0.05%** | 0.68% | 1.70% | 0.0040 | 0.0096 | 0.0069 | `0.0004710315591144` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Motion-Transf` | frozen | **V2T** | NE | 112 Val Videos | **0.13%** | 0.93% | 1.60% | 0.0051 | 0.0035 | 0.0024 | `0.0013333333333333` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `EN-only` | finetuned | **T2V** | EN | 112 Val Videos | **0.19%** | 0.00% | 0.00% | 0.0000 | 0.0000 | 0.0000 | `0.0019221227822264` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `EN-only` | finetuned | **V2T** | EN | 112 Val Videos | **0.19%** | 0.00% | 0.00% | 0.0000 | 0.0000 | 0.0000 | `0.0019221227822264` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `NE-only` | finetuned | **T2V** | NE | 112 Val Videos | **0.30%** | 0.00% | 0.00% | 0.0000 | 0.0000 | 0.0000 | `0.0029819437902339` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `NE-only` | finetuned | **V2T** | NE | 112 Val Videos | **0.30%** | 0.00% | 0.00% | 0.0000 | 0.0000 | 0.0000 | `0.0029819437902339` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Bilingual` | finetuned | **T2V** | BILINGUAL | 112 Val Videos | **0.19%** | 0.00% | 0.00% | 0.0000 | 0.0000 | 0.0000 | `0.0019221227822264` | decimal [0,1] (needs * 100) |
| `10` | SigLIP2 (SO400M/14-384) | `Bilingual` | finetuned | **V2T** | BILINGUAL | 112 Val Videos | **0.19%** | 0.00% | 0.00% | 0.0000 | 0.0000 | 0.0000 | `0.0019221227822264` | decimal [0,1] (needs * 100) |
| `11` | X-CLIP (CFCT) | `CFCT (Message-Passing Transformer)` | Zero-Shot Baseline | **T2V** | EN | 112 Val Videos | **13.65%** | 27.78% | 37.14% | 0.1998 | 0.2207 | 0.2400 | `0.1365079365079365` | decimal [0,1] (needs * 100) |
| `11` | X-CLIP (CFCT) | `CFCT (Message-Passing Transformer)` | Zero-Shot Baseline | **V2T** | EN | 112 Val Videos | **16.07%** | 27.68% | 38.39% | 0.2174 | 0.1350 | 0.1445 | `0.1607142857142857` | decimal [0,1] (needs * 100) |
| `11` | X-CLIP (CFCT) | `CFCT (Message-Passing Transformer)` | Zero-Shot Baseline | **T2V** | NE | 112 Val Videos | **10.95%** | 26.83% | 36.98% | 0.1779 | 0.1981 | 0.2228 | `0.1095238095238095` | decimal [0,1] (needs * 100) |
| `11` | X-CLIP (CFCT) | `CFCT (Message-Passing Transformer)` | Zero-Shot Baseline | **V2T** | NE | 112 Val Videos | **13.39%** | 27.68% | 34.82% | 0.1948 | 0.1254 | 0.1315 | `0.1339285714285714` | decimal [0,1] (needs * 100) |
| `11` | X-CLIP (CFCT) | `CFCT (lf=0.2, lv=1.0)` | Fine-Tuned | **T2V** | EN | 112 Val Videos | **0.79%** | 3.97% | 10.32% | 0.0257 | 0.0471 | 0.0431 | `0.0079365079365079` | decimal [0,1] (needs * 100) |
| `11` | X-CLIP (CFCT) | `CFCT (lf=0.2, lv=1.0)` | Fine-Tuned | **V2T** | EN | 112 Val Videos | **0.89%** | 2.68% | 4.46% | 0.0154 | 0.0233 | 0.0129 | `0.0089285714285714` | decimal [0,1] (needs * 100) |
| `12` | CLIP4Clip-MeanP | `meanP (Mean Temporal Pooling)` | Zero-Shot Baseline | **T2V** | EN | 112 Val Videos | **16.83%** | 31.59% | 40.95% | 0.2369 | 0.2557 | 0.2775 | `0.1682539682539682` | decimal [0,1] (needs * 100) |
| `12` | CLIP4Clip-MeanP | `meanP (Mean Temporal Pooling)` | Zero-Shot Baseline | **V2T** | EN | 112 Val Videos | **17.86%** | 32.14% | 37.50% | 0.2350 | 0.1589 | 0.1671 | `0.1785714285714285` | decimal [0,1] (needs * 100) |
| `12` | CLIP4Clip-MeanP | `meanP (Mean Temporal Pooling)` | Zero-Shot Baseline | **T2V** | NE | 112 Val Videos | **16.35%** | 32.22% | 39.52% | 0.2338 | 0.2521 | 0.2722 | `0.1634920634920635` | decimal [0,1] (needs * 100) |
| `12` | CLIP4Clip-MeanP | `meanP (Mean Temporal Pooling)` | Zero-Shot Baseline | **V2T** | NE | 112 Val Videos | **18.75%** | 30.36% | 37.50% | 0.2396 | 0.1585 | 0.1705 | `0.1875` | decimal [0,1] (needs * 100) |
| `12` | CLIP4Clip-MeanP | `meanP (Fine-Tuned InfoNCE)` | Fine-Tuned | **T2V** | EN | 112 Val Videos | **9.52%** | 22.22% | 30.95% | 0.1522 | 0.1723 | 0.1889 | `0.0952380952380952` | decimal [0,1] (needs * 100) |
| `12` | CLIP4Clip-MeanP | `meanP (Fine-Tuned InfoNCE)` | Fine-Tuned | **V2T** | EN | 112 Val Videos | **8.93%** | 17.86% | 21.43% | 0.1305 | 0.1031 | 0.1012 | `0.0892857142857142` | decimal [0,1] (needs * 100) |
| `12` | CLIP4Clip-MeanP | `meanP (Fine-Tuned InfoNCE)` | Fine-Tuned | **T2V** | EN | 112 Val Videos | **10.48%** | 24.13% | 34.60% | 0.1695 | 0.1885 | 0.2106 | `0.1047619047619047` | decimal [0,1] (needs * 100) |
| `12` | CLIP4Clip-MeanP | `meanP (Fine-Tuned InfoNCE)` | Fine-Tuned | **V2T** | EN | 112 Val Videos | **8.93%** | 21.43% | 25.00% | 0.1375 | 0.1119 | 0.1099 | `0.0892857142857142` | decimal [0,1] (needs * 100) |
| `12` | CLIP4Clip-MeanP | `meanP (Fine-Tuned InfoNCE)` | Fine-Tuned | **T2V** | EN | 112 Val Videos | **12.86%** | 27.78% | 35.40% | 0.1917 | 0.2108 | 0.2299 | `0.1285714285714285` | decimal [0,1] (needs * 100) |
| `12` | CLIP4Clip-MeanP | `meanP (Fine-Tuned InfoNCE)` | Fine-Tuned | **V2T** | EN | 112 Val Videos | **13.39%** | 21.43% | 28.57% | 0.1693 | 0.1408 | 0.1397 | `0.1339285714285714` | decimal [0,1] (needs * 100) |
