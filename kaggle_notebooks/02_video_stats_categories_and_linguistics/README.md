# 02 · Video Statistics, Category Discovery & Caption Linguistics

## Executive Summary & Fact Sheet

This notebook performs a **comprehensive exploratory data analysis (EDA), structural profiling, and visual categorization** of the bilingual Nepali–English video-text retrieval dataset (REGICON project). It evaluates physical video properties, identifies near-duplicate clips using perceptual hashing, creates a leak-free source-stratified train/val split, discovers semantic video clusters using OpenCLIP embeddings, and conducts deep linguistic analysis on both English and Devanagari Nepali captions.

---

### Key Fact Table: Video Statistics & Dataset Profile

| Metric / Dimension | Value / Distribution | Notes & Significance |
| :--- | :--- | :--- |
| **Total Video Files Profiled** | **851 clips** | Stored in `annotated/unique_videos/` |
| **Video Duration (seconds)** | Mean: **9.82s** ± 3.09s (Median: 9.17s, Min: 2.12s, Max: 18.83s) | Well-suited for short-clip retrieval models |
| **Frame Rate (FPS)** | Mean: **32.45** ± 10.07 (Median: 30.0, Min: 14.50, Max: 60.0) | Standard 30/60 fps distributions |
| **Primary Video Resolution** | **1920 × 1080 (1080p)**: 800 videos (**94.0%**) | High-definition baseline consistency |
| **Secondary Resolutions** | 4K (3840×2160): 23 (2.7%) \| 720p: 6 (0.7%) \| Other: 22 (2.6%) | Minimal resolution variance |
| **Frame Count per Video** | Mean: **318.65** ± 136.96 (Median: 267.0, Min: 51, Max: 811) | Sufficient density for multi-frame subsampling |
| **Perceptual Near-Duplicates** | **290 clip pairs** with Hamming Distance $\le 10$ | Identified via 3-frame `imagehash` (pHash) |
| **Distinct Video Sources** | **46 distinct sources** (e.g. `others123`: 552, `video`: 162) | Extracted from filename prefixes |
| **Leak-Free Train/Val Split** | **Train: 686 clips (80.6%)** \| **Val: 165 clips (19.4%)** | Stratified by source group; zero split leakage |

---

### Visual Category Discovery Fact Table (OpenCLIP ViT-B/32)

K-Means clustering on 8-keyframe mean-pooled OpenCLIP embeddings ($d=512$):

| Cluster ID | Sample Count | % Share | Top TF-IDF Keywords | Semantic Interpretation |
| :---: | :---: | :---: | :--- | :--- |
| **Cluster 0** | 263 | 35.1% | *woman, man, scene, traditional, field* | Cultural activities, daily village life, festivals (Gaura, Damaha) |
| **Cluster 4** | 211 | 28.1% | *ground, event, people, walking, outdoor* | General outdoor gatherings, ceremonies, scenery |
| **Cluster 1** | 130 | 17.3% | *volleyball, players, team, game, match, white* | Indoor/court volleyball matches and players |
| **Cluster 3** | 123 | 16.4% | *ceremony, music, dance, gathering, clothes* | Folk dance, musical performance (Deuda, rituals) |
| **Cluster 2** | 23 | 3.1% | *volleyball, spectators, red, sand, net* | Sand/beach volleyball tournaments |
| **Optimal $k$** | **$k = 5$** | **Silhouette: 0.208** | Evaluated for $k \in [2, 10]$ | Distinct separation visible in 2D UMAP projection |

---

### Caption Linguistics & Lexical Diversity Fact Table

| Linguistic Dimension | English Captions (`EN`) | Nepali Captions (`NE`) | Notes & Comparison |
| :--- | :--- | :--- | :--- |
| **Total Captions Analyzed** | 4,246 | 4,246 | Paired 1:1 with 750 annotated videos |
| **Unique Vocabulary Size** | **3,600 unique words** | **6,248 unique words** | Morphologically rich Devanagari inflections |
| **Mean Length per Caption** | **15.1 words** | **76.9 characters** (~13–15 words) | Balanced sentence-level descriptive detail |
| **Unique Characters** | 26 Latin letters | **126 Devanagari characters** | Includes matras, virama, conjunct glyphs |
| **Type-Token Ratio (TTR)** | **0.0560** | — | Indicates vocabulary reuse across action domains |
| **Templated Captions ($>0.85$ sim)** | **0 videos (0.0%)** | — | Captions are non-templated human descriptions |

---

## Methodology & Pipeline Architecture

```mermaid
flowchart TD
    A["Video Files (851 MP4s) + Captions"] --> B["Section 1-3: Quality Audit & Physical Metadata Extraction"]
    B --> C["pHash Near-Duplicate Detection<br/>(Hamming distance <= 10 on 3 sample frames)"]
    B --> D["Source Grouping & Split Generation<br/>(Stratified by source prefix -> train: 686, val: 165)"]
    A --> E["Section 4: Visual Feature Extraction<br/>(OpenCLIP ViT-B/32, 8 keyframes/clip -> 512d)"]
    E --> F["K-Means Cluster Optimization<br/>(Silhouette sweep k=2..10 -> Best k=5)"]
    F --> G["Category Labeling & UMAP 2D Projection"]
    A --> H["Section 5: Caption Linguistics<br/>(Word freq, character sets, TF-IDF intra-video similarity)"]
    H --> I["Section 6: M-CLIP Cross-Lingual Alignment<br/>(multilingual-clip / XLM-R)"]
    I -.->|Encountered PyTorch meta-device runtime error| J["Section 7: Modality Gap & Retrieval Baseline (Unexecuted)"]
```

1. **Physical Video Auditing**:
   - Reads container metadata via `cv2.VideoCapture` / `ffprobe` to compute exact durations, frame rates, resolutions, and total frame counts.
2. **Perceptual Deduplication & Split Integrity**:
   - Samples 3 frames per video, computes perceptual hash via `imagehash`, and identifies duplicate clips ($\le 10$ bits difference).
   - Groups clips by source stem (`others123`, `deuda`, `damaha`, etc.) to generate `split_ids.csv`, eliminating data leakage between train and val.
3. **Visual Representation & Category Discovery**:
   - Uses frozen OpenCLIP (`ViT-B/32`) to extract 8 uniform keyframes per video, creating a `(750, 8, 512)` tensor.
   - Computes K-Means clustering across candidate cluster counts ($k \in [2, 10]$), achieving peak silhouette score of 0.208 at $k=5$.
   - Projects 512-dimensional embeddings into 2D using UMAP (`figures/umap_videos.png`).
4. **Bilingual Linguistic Analysis**:
   - Evaluates vocabulary distributions, character encodings, and verifies caption diversity by measuring pairwise intra-video caption similarity (confirming 0 template-generated descriptions).

---

## Execution Status & Error Analysis

- **Completed Sections**:
  - Sections 1–5 executed fully, writing metadata, clusters, split mappings, and generating all visualization figures.
- **Section 6 Failure (M-CLIP Loading)**:
  - **Cell 29 Error**: `RuntimeError: You are using 'from_pretrained' with a meta device context manager or 'torch.set_default_device(\'meta\')'. This is an anti-pattern as 'from_pretrained' wants to load existing weights.`
  - **Root Cause**: Hugging Face Hub / PyTorch 2.x regression in `multilingual_clip.pt_multilingual_clip` where weight loading collided with meta-tensor contexts.
  - **Impact**: Cross-lingual M-CLIP alignment and Section 7's zero-shot retrieval baseline were halted in this notebook run. *(Note: Full baseline retrieval evaluation was successfully executed in the dedicated SigLIP2 notebook `03_siglip2_embedding_extraction_and_baseline.ipynb`).*

---

## Output Artifacts Specification

| Output File | Format | Description / Content |
| :--- | :--- | :--- |
| `video_metadata.csv` | CSV | Video dimensions, duration, fps, frame count for all 851 clips. |
| `split_ids.csv` | CSV | Stratified split assignment (`train` = 686, `val` = 165) preventing source leakage. |
| `near_duplicates.csv` | CSV | Identified near-duplicate video pairs based on pHash hamming distance. |
| `video_categories.csv` | CSV | Cluster assignments ($k=5$) for all 750 annotated videos. |
| `video_keyframe_clip_emb.npy` | NumPy | Precomputed OpenCLIP ViT-B/32 frame embeddings `(750, 8, 512)`. |
| `video_embed_ids.json` | JSON | Ordered list of video filenames corresponding to the numpy tensor rows. |
| `figures/umap_videos.png` | PNG | 2D UMAP scatter visualization of the 5 discovered video categories. |
| `figures/silhouette.png` | PNG | Silhouette score curve across $k=2..10$. |
| `figures/en_stats.png` / `ne_stats.png` | PNG | Word/character length distributions for English and Nepali captions. |
| `figures/en_wordcloud.png` | PNG | Lexical wordcloud of dominant English vocabulary. |
| `figures/caption_diversity.png` | PNG | Intra-video pairwise cosine similarity distribution. |
