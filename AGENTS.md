# AGENTS.md — Video-Text Retrieval (REGICON Paper)

## Project Overview
Bilingual Nepali-English video-text retrieval pipeline for REGICON conference paper.
Model: SigLIP2 So400m/14-384 (`google/siglip2-so400m-patch14-384`)

## Directory Structure

```
D:\t2v_v2t\
├── AGENTS.md
├── analysis/
│   ├── 01_eda_embeddings_baselines.ipynb   ← RUN ON KAGGLE (NB1)
│   ├── 02_aggregation_finetuning_eval.ipynb ← RUN ON KAGGLE (NB2)
│   ├── full_analysis.ipynb                 ← Original analysis (verified)
│   ├── _build_pipeline_notebooks.py        ← Generator script
│   ├── _patch_*.py                         ← Various patch scripts
│   └── 01_dataset_assembly_and_quality.ipynb
├── dataset/
│   ├── analysis_outputs/
│   │   ├── master_dataset.csv              ← Canonical dataset (4,246 pairs)
│   │   ├── video_metadata.csv              ← Duration/resolution/FPS
│   │   ├── split_ids.csv                   ← Source-level train/val split
│   │   ├── quality_report.json             ← Paper-ready coverage numbers
│   │   ├── video_master.csv                ← Per-video counts/flags
│   │   ├── near_duplicates.csv             ← Perceptual hash duplicates
│   │   └── figures/                        ← Generated plots
│   └── annotated/
│       ├── english.csv                     ← English captions source
│       ├── nepali.csv                      ← Nepali captions source
│       └── unique_videos/                  ← 851 mp4 clips
└── unique_videos/                          ← (symlink or copy of above)
```

## Dataset Stats
- 4,246 bilingual pairs, 750 unique videos, ~851 mp4 files
- Video: mean 9.8s, median 9.2s, range 2–19s, ~30fps, 800/851 are 1080p
- 100 videos have ords 5–9 that duplicate 0–4 (effectively 5 real captions each)

## Kaggle Setup (Two Separate Datasets)

| Kaggle Dataset Name | Mount Path | Contents |
|---|---|---|
| `final-retrival` | `/kaggle/input/datasets/shivramsaud/final-retrival/outputs/` | `master_dataset.csv` |
| `video-clip` | `/kaggle/input/datasets/shivramsaud/video-clip/annotated/` | `unique_videos/*.mp4` |

**Attach BOTH datasets as Input Data to each Kaggle notebook.**

## Kaggle Execution

### Account 1: NB1 + NB2a (runs sequentially)
1. Upload `01_eda_embeddings_baselines.ipynb` as Kaggle Notebook
2. Attach both datasets above
3. Set accelerator: GPU (T4)
4. Run full notebook → produces embeddings
5. After completion: download `/kaggle/working/outputs/` folder
6. Upload outputs as new Kaggle Dataset (`nb1-outputs`)
7. Upload `02a_aggregation_comparison.ipynb` (T2V direction)
8. Attach `nb1-outputs` + original two datasets
9. Run → produces `agg_t2v_comparison.csv`, `finetune_t2v_results.csv`

### Account 2: NB1 + NB2b (runs sequentially, in parallel with Account 1)
1. Upload `01_eda_embeddings_baselines.ipynb` (same as Account 1)
2. Attach both datasets, run → produces embeddings
3. Upload `02b_finetuning_eval.ipynb` (V2T direction)
4. Attach embeddings + original datasets
5. Run → produces `agg_v2t_comparison.csv`, `finetune_v2t_results.csv`

**Both accounts run simultaneously. 9hr T4 session each = 18hr total.**

## Path Configuration (In Both Notebooks)

```python
KAGGLE_CAPTIONS = "/kaggle/input/datasets/shivramsaud/final-retrival/outputs"
KAGGLE_VIDEOS   = "/kaggle/input/datasets/shivramsaud/video-clip/annotated"
LOCAL_FALLBACK  = "D:/t2v_v2t/dataset"

# Auto-detects Kaggle vs local:
CAPTIONS_ROOT = ...  # master_dataset.csv location
VIDEOS_ROOT   = ...  # unique_videos/ location
OUTPUT_DIR    = "/kaggle/working/outputs"  # all outputs saved here
VIDEO_DIR     = VIDEOS_ROOT + "/unique_videos"
MASTER_CSV    = CAPTIONS_ROOT + "/master_dataset.csv"
```

## NB1: EDA, Embeddings, Baselines (37 cells)

### Cell Execution Order
0. **All imports** — os, sys, json, time, glob, numpy, pandas, torch, tqdm, gc
1. Markdown header
2. Markdown description
3. **Path setup** — CAPTIONS_ROOT, VIDEOS_ROOT, OUTPUT_DIR, MASTER_CSV, VIDEO_DIR
4. **GPU setup** — `torch.cuda.get_device_properties(0).total_memory` (NOT total_mem)
5. **Install deps** — seaborn, scikit-learn
6. **EDA** — master_dataset.csv stats, caption lengths, video stats
7. **Video metadata** — cv2 extraction with cache guard
8. Markdown: Gemma tokenizer
9. Video metadata (cache-guarded)
10. Markdown: frame sampling
11. Markdown: architecture
12. Markdown: memory calculation
13. **Gemma tokenizer analysis** — vocab, token costs, NE coverage
14. Markdown: frame sampling
15. Markdown
16. Markdown: SigLIP2 architecture
17. Markdown
18. Markdown: memory
19. Markdown
20. Markdown
21. **Memory calculation** — VISION_DIM=1152, TEXT_DIM=1152, patches, VRAM
22. Markdown: embedding extraction
23. Markdown
24. Markdown
25. Markdown: baselines
26. **SigLIP2 load** — AutoModel, AutoProcessor, vision_encoder, text_encoder + function defs
27. **Frame embedding extraction** — incremental (every 50 videos), resumable
28. **Text embedding extraction** — EN + NE, saved separately
29. **Metrics** — eval_t2v, eval_v2t, eval_single, comprehensive_eval + all metric functions
30. **Gallery build** — single-frame (image baseline) + multi-frame (video) galleries
31. **Baseline evaluation** — T2V + V2T for EN/NE/bilingual × single-frame + multi-frame
32. **Save results** — baseline_results.csv with task + gallery columns

### Incremental Saves (NB1)
- `siglip2_frame_embs.pt` + `siglip2_frame_ids.json` — every 50 videos
- `siglip2_frame_progress.json` — resume file (deleted after completion)
- `siglip2_text_en_embs.pt`, `siglip2_text_ne_embs.pt` — after each language
- `baseline_results.csv` — after each language setting
- `video_metadata.csv` — cached, skips if exists

## NB2: Aggregation, Fine-tuning, Final Eval (split into NB2a + NB2b)

### NB2a: T2V Direction (Account 1)
**Runs after NB1 on same account.** All aggregation methods + fine-tuning, T2V only.

Cell Execution Order:
0. **All imports** — os, sys, json, time, glob, numpy, pandas, torch, tqdm
1. Markdown header (T2V direction)
2. **Path setup** — CAPTIONS_ROOT, VIDEOS_ROOT, OUTPUT_DIR
3. **GPU setup** — `total_memory` (NOT total_mem)
4. **Load cached embeddings** — from NB1 outputs (asserts they exist, no extraction)
5. **Build index structures** — vid_lookup, master_valid, unique_vids, gallery_to_query
6. **Metrics** — eval_t2v, eval_v2t, eval_single + all metric functions
7. Markdown: aggregation methods
8. **Aggregation methods** — MeanPooling, MaxPooling, AttentionPooling, Conv1DPooling, TransformerAggregation, XPool, CrossAttention,TemporalAttention,TS2Net,VideoMAE2Aggregation, learned_query
9. **Evaluate all methods (T2V only)** — incremental saves to `agg_t2t_comparison.csv`
10. Markdown: VRAM allocation + LoRA
11. **compute_training_config** — auto batch size, LR, epochs from VRAM + time
12. Markdown: fine-tuning
13. **Check remaining time** — decide which configs to run
14. **LoRA implementation** — manual, no peft dependency
15. **train_and_eval** — with eval_t2v, checkpoint saving, batched eval
16. **Run configs** — EN-only, NE-only, Bilingual, incremental saves
17. **Combine results** — frozen + fine-tuned → `final_t2t_results.csv`
18. Markdown: summary

**Outputs**: `agg_t2v_comparison.csv`, `finetune_t2v_results.csv`, `final_t2v_results.csv`

### NB2b: V2T Direction (Account 2)
**Runs after NB1 on same account, in parallel with NB2a.** All aggregation methods + fine-tuning, V2T only.

Identical structure to NB2a but evaluates **V2T** direction:
- Cell 9: evaluates all methods with `eval_v2t` (not `eval_t2v`)
- Cell 15: `train_and_eval` uses `eval_v2t` for eval
- Cell 17: configs use V2T evaluation
- Cell 18: saves `final_v2t_results.csv`

**Outputs**: `agg_v2t_comparison.csv`, `finetune_v2t_results.csv`, `final_v2t_results.csv`

### Why Two Notebooks?
- Each aggregation method needs fine-tuning — too heavy for 9hr session
- Split by direction: T2V (Account 1) + V2T (Account 2)
- Both run simultaneously: 2 × 9hr = 18hr total

### Train/Val Split
```python
# VIDEO-LEVEL split: no video appears in both train and val
all_videos = sorted(master_valid["video_filename"].unique())
np.random.seed(42)
shuffled = all_videos.copy()
np.random.shuffle(shuffled)
n_val = max(1, int(len(shuffled) * 0.15))
val_videos = set(shuffled[:n_val])
train_videos = set(shuffled[n_val:])
```
This prevents data leakage where multiple captions from the same video end up in different splits.

### Incremental Saves (NB2)
- `agg_t2v_comparison.csv` / `agg_v2t_comparison.csv` — after each method
- `checkpoints/{config}_best.pt` — after each fine-tuning epoch
- `train_log_{config}.csv` — after each epoch
- `finetune_t2v_results.csv` / `finetune_v2t_results.csv` — after each config
- `final_t2v_results.csv` / `final_v2t_results.csv` — combined results

## Technical Details

### SigLIP2 API
```python
# Correct attribute access (HuggingFace transformers):
vision_dim = siglip2.config.vision_config.hidden_size  # 1152
text_dim   = siglip2.config.text_config.hidden_size    # 1152

# WRONG — does not exist:
# siglip2.vision_embed_dim  ← AttributeError
# siglip2.text_embed_dim    ← AttributeError

# Correct sub-modules:
vision_encoder = siglip2.vision_model
text_encoder   = siglip2.text_model
```

### GPU Properties
```python
# Correct:
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

# WRONG — does not exist:
# torch.cuda.get_device_properties(0).total_mem  ← AttributeError
```

### Frame Sampling (VideoMAE2-style)
```python
# Dynamic frame count based on video duration
n_frames = max(4, min(12, int(duration / 2)))
indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)
```

### CSV Parsing
```python
fn, _, cap = line.partition(",")  # splits on FIRST comma only (safe for captions with commas)
```

### Gemma Tokenizer (SigLIP2 native)
- Vocab: 256,128 tokens
- Nepali: native support, ~2.0x token tax vs English
- No separate M-CLIP needed (fails on Kaggle with transformers5.x anyway)

### Loss Functions
- Sigmoid (SigLIP-style): `F.binary_cross_entropy_with_logits`
- InfoNCE (CLIP-style): `F.cross_entropy` with temperature scaling

## Evaluation Framework

### Directions
- **T2V** (Text-to-Video): text query → retrieve video from gallery
- **V2T** (Video-to-Text): video query → retrieve text from gallery

### Gallery Types
- **Per-caption frame** (image-text baseline): each caption maps to its sequential frame based on ordinal position (ord=0→frame 0, ord=1→frame 1, etc.) — tests temporal alignment
- **Multi-frame** (video-text): mean pool over 8 frames — our video extension

### Per-Caption Frame Mapping Logic
```python
# For a video with N captions and 8 sampled frames:
if n_caps > 1:
    frame_idx = ord * (N_FRAMES - 1) // (n_caps - 1)
else:
    frame_idx = N_FRAMES // 2  # middle frame for single-caption videos
frame_idx = min(frame_idx, N_FRAMES - 1)
```
Captions are sequential (describe video as it progresses), so each caption maps to its corresponding temporal position in the video.

### Evaluation Matrix (NB1 Baselines)
| Lang | Gallery | Task | Description |
|------|---------|------|-------------|
| EN | Per-caption frame | T2V | Find right frame for caption |
| EN | Per-caption frame | V2T | Find right caption for frame |
| EN | Multi-frame | T2V | Find right video for caption |
| EN | Multi-frame | V2T | Find right caption for video |
| NE | Per-caption frame | T2V | ... |
| NE | Per-caption frame | V2T | ... |
| NE | Multi-frame | T2V | ... |
| NE | Multi-frame | V2T | ... |
| EN+NE | Per-caption frame | T2V | ... |
| EN+NE | Per-caption frame | V2T | ... |
| EN+NE | Multi-frame | T2V | ... |
| EN+NE | Multi-frame | V2T | ... |

### Functions
- `eval_t2v(text_embs, gallery, q2g_map)` — text→video retrieval
- `eval_v2t(text_embs, gallery, q2g_map)` — video→text retrieval (inverted similarity)
- `eval_single(text_embs, gallery, q2g_map)` — alias for eval_t2v (NB2 backward compat)
- `comprehensive_eval(...)` — legacy wrapper for eval_t2v
- `_eval_retrieval(query_embs, gallery, q2g_map)` — core retrieval eval engine

## Evaluation Metrics
R@1, R@5, R@10, mAP, nDCG@10, DCG@10, MRR, MAP@10, HITS@1

## Known Issues
- 1-video EN/NE mismatch (inner merge silently drops unmatched NE caption) — acceptable
- M-CLIP section fails on Kaggle (transformers5.x `meta device` error) — not needed
- `total_mem` does not exist on Kaggle T4 — use `total_memory`
- `siglip2.vision_embed_dim` does not exist — use `siglip2.config.vision_config.hidden_size`

## User Constraints
- "Don't do it yourself, only give notebooks"
- Use GPU when it saves time
- Automate everything from single scripts
- Pre-compute embeddings once
- Dynamic VRAM/hyperparameter allocation
- 9hr Kaggle T4 session per account (2 accounts = 18hr total)
- Everything must checkpoint/resume after crash

## Environment
- Windows/PowerShell locally
- Python 3.13.14, torch 2.13.0+cpu locally
- Kaggle: T4 GPU (16GB VRAM), Python 3.12, transformers 4.x
