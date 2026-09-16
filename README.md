# Bilingual Video–Text Retrieval (Nepali–English) — REGICON

> **SigLIP2 • CLIP4Clip • X-CLIP • M-CLIP · Video retrieval for low-resource Devanagari**

[![Paper](https://img.shields.io/badge/Paper-REGICON-blue?style=flat-square)](./kaggle_notebooks/ALL_EXPERIMENTS_RESULTS_AND_LEADERBOARD.md)
[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-T4%20x2%20GPU-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](./LICENSE)
[![Hugging Face](https://img.shields.io/badge/Model-SigLIP2--SO400M--14--384-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/google/siglip2-so400m-patch14-384)

**Bilingual (Nepali–English) video–text retrieval** for REGICON: 4,246 caption–video pairs, 750 captioned videos (851 files), rigorous source-stratified evaluation, and a 277-configuration benchmark across **SigLIP2**, **CLIP4Clip+M-CLIP**, and **X-CLIP (CFCT)**.

**Best result:** **27.68% R@1 / 0.364 MRR (T2V, English, SigLIP2 zero-shot)** on the 112-video held-out validation set • **18.75% R@1 (V2T, Nepali, M-CLIP)** with near-perfect cross-lingual parity (ΔR@1 ≤ 0.5%).

---

## Table of Contents

- [Highlights](#highlights)
- [Dataset](#dataset)
- [Results at a Glance](#results-at-a-glance)
- [Methods](#methods)
- [Repository Structure](#repository-structure)
- [Quick Start](#quick-start)
- [Kaggle Execution](#kaggle-execution)
- [Evaluation](#evaluation)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

---

## Highlights

- **Low-resource Devanagari retrieval that actually works.** SigLIP2's Gemma tokenizer incurs a **2.02× Nepali token tax**, yet retrieval parity holds; **M-CLIP (XLM-R Large → CLIP)** reduces it to **1.18×** and delivers **16.35% (NE) vs 16.83% (EN) T2V R@1** with CLIP4Clip — effectively no language penalty.
- **Temporal modelling matters.** Pure static mean-pooling is a strong baseline; a lightweight **attention pool (+InfoNCE)** is the only trainable head that consistently improves T2V, while heavier transformers overfit on 112 val videos.
- **CFCT shines zero-shot.** X-CLIP's Cross-Frame Communication Transformer reaches **13.65% EN T2V / 16.07% EN V2T R@1** without any fine-tuning — best among models that natively model time.
- **Reproducibility first.** Cryptographically pinned source-stratified splits, deterministic seeds, per-method incremental CSV checkpointing, resume-from-crash frame embedding extraction (every 50 videos), and dynamic VRAM-aware batch sizing for 9 h Kaggle T4 sessions.
- **277 experiments, one leaderboard.** [`ALL_EXPERIMENTS_RESULTS_AND_LEADERBOARD.md`](kaggle_notebooks/ALL_EXPERIMENTS_RESULTS_AND_LEADERBOARD.md) unifies metrics with explicit `%` vs `[0,1]` scaling audit; [`MODELS_AND_METHODS_COMPENDIUM.md`](kaggle_notebooks/MODELS_AND_METHODS_COMPENDIUM.md) documents every encoder, aggregator, loss, and fusion strategy.

---

## Dataset

| Property | Value |
|---|---|
| **Pairs** | **4,246 bilingual pairs** (EN+NE, 1:1 ordinal-aligned, Unicode NFC) |
| **Videos** | **750 captioned** (of 851 files in `unique_videos/`; 101 uncaptioned) · 46 filename sources |
| **Duration** | mean **9.82 s** · median 9.17 s · range 2.1–18.8 s |
| **Resolution / FPS** | **94% 1080p (1920×1080)**, 2.7% 4K · mean 32.5 fps (30/60) |
| **Caption density** | ~5.66 caps/video · 100 videos have ordinals 5–9 duplicating 0–4 |
| **Split** | **source-stratified, video-level** — train 686 (80.6%) / val 165 (19.4%), zero leakage (`split_ids.csv`, `split_provenance.json`) |
| **Canonical table** | `dataset/analysis_outputs/master_dataset.csv` (or at Kaggle: `final-retrival/outputs/master_dataset.csv`) |

> **No video appears in both train and val**, even though each video has ~5 captions. See `kaggle_notebooks/02_video_stats_categories_and_linguistics/` for pHash near-duplicate analysis (290 pairs ≤ Hamming 10), umap/silhouette clustering, and linguistic stats.

---

## Results at a Glance

All numbers below are on the **112-video held-out validation set** (614 caps/language); R@K in **%**, MRR/mAP/nDCG ∈ [0,1]. Full 277-row table with scaling audit: [`ALL_EXPERIMENTS_RESULTS_AND_LEADERBOARD.md`](kaggle_notebooks/ALL_EXPERIMENTS_RESULTS_AND_LEADERBOARD.md).

### Global Champions

| Category | Model | Method | Task / Lang | **R@1** | R@5 | R@10 | MRR |
|---|---|---|---|---:|---:|---:|---:|
| **Zero-shot EN (overall)** | SigLIP2 SO400M/14-384 | `mean/mean` (fixed eval) | T2V EN | **27.68** | 42.86 | 54.46 | **0.364** |
| **Zero-shot NE (overall)** | CLIP4Clip+M-CLIP | `meanP` | V2T NE | **18.75** | 30.36 | 37.50 | **0.240** |
| **X-CLIP zero-shot** | X-CLIP CFCT | CFCT message-passing | V2T EN | **16.07** | 27.68 | 38.39 | **0.217** |
| **Trainable head** | SigLIP2 | `attn + sigmoid` | T2V EN | **21.82** | 38.27 | 48.37 | **0.314** |
| **Bilingual trainable** | SigLIP2 | `attn + InfoNCE` | T2V BI-mean | **19.87** | 36.64 | 46.09 | **0.293** |
| **Bake-off frozen best** | SigLIP2 | `mean/max` | T2V BI-mean | **6.25** | 9.82 | 14.29 | **0.096** |

### Cross-Lingual Parity (CLIP4Clip+M-CLIP, zero-shot, `meanP`)

| Task | EN R@1 | NE R@1 | Δ |
|---|---:|---:|---:|
| **T2V** | 16.83% | 16.35% | **0.48%** |
| **V2T** | 17.86% | **18.75%** | **−0.89%** (NE wins) |

> **Takeaway:** M-CLIP's projection of XLM-RoBERTa Large (1024-d) into CLIP ViT-B/32 space (512-d) eliminates the usual low-resource penalty.

<details>
<summary><strong>Why frozen retrieval looks "low" on the full gallery</strong></summary>

Evaluated against all **4,246 captions**, random R@1 = 1/4246 ≈ 0.024%. Frozen SigLIP2 multi-frame T2V achieves ~0.21% R@1 there; the 27.68% above uses the standard **112-video val gallery** (random = 0.89%) with corrected multi-caption ranking where any caption of the target video counts. Both are reported; see Section 1 of the leaderboard doc for the scaling reconciliation.
</details>

---

## Methods

### Model Families

| Family | Checkpoint | Vision | Text (NE) | Dim | Notebook(s) |
|---|---|---|---|---|---|
| **SigLIP2** | `google/siglip2-so400m-patch14-384` | ViT-SO400M/14, 384², 14² patches | Gemma tokenizer (256k, 2.02× tax) | **1152** | `03`, `04`, `05`, `10` |
| **CLIP4Clip+M-CLIP** | `openai/clip-vit-base-patch32` + `M-CLIP/XLM-Roberta-Large-Vit-B-32` | ViT-B/32, 224² | XLM-R Large + linear proj (1.18× tax) | **512** (1024→512) | `06`, `08`, `09`, `12` |
| **X-CLIP CFCT** | same CLIP + M-CLIP + CFCT | ViT-B/32 | M-CLIP | **512** | `11` |
| Prototypes | DistilBERT / XLM-R Base | ViT-B/32 | multilingual | 512 | `06`, `07` |

Deep dive: [`MODELS_AND_METHODS_COMPENDIUM.md`](kaggle_notebooks/MODELS_AND_METHODS_COMPENDIUM.md).

### Temporal Aggregation

Raw frames → `X ∈ ℝ^{B×T×D}` (T=8 typical) → one `v ∈ ℝ^{D}` for retrieval against `t ∈ ℝ^{D}`.

| Aggregator | Type | Params (D=1152) | Idea |
|---|---:|---:|---|
| `mean` / `meanP` | frozen | 0 | `L2(mean_t f_t)` — strong, no overfit |
| `max` · `center` · `median` · `stride2` | frozen | 0 | peak / midpoint / robust variants |
| `attn` | trainable | ~295 K | `softmax(MLP(f_t))` weighted mean |
| `conv` | trainable | ~1.33 M | `Conv1D(k=3)` → mean |
| `mha` / `trans` | trainable | ~10.6 M / ~4.2 M | self-attention + `[CLS]` or pos-embed Transformer |
| `CFCT` (X-CLIP) | trainable | ~3.1 M | cross-frame message passing |
| `tight` (CLIP4Clip) | trainable | ~4.2 M | text-conditioned cross-attention |

All are evaluated with **embedding-level fusion** (`BI-mean`: `t_bi = L2(t_en+t_ne)`) and **score-level fusion** (`BI-max`: `max(s_en, s_ne)`), plus bilingual InfoNCE.

### Losses

- **Symmetric InfoNCE** — `0.5·(CE(logits)+CE(logitsᵀ)) / τ`, τ=0.07 learnable/fixed
- **SigLIP Sigmoid** — `BCEWithLogits` on pairwise `2·I−1` labels
- **Dual video+frame (X-CLIP)** — `L_vid + 0.2·L_frame`

### Evaluation

- **Directions:** T2V (text→video) · V2T (video→text, inverted similarity)
- **Galleries:** per-caption frame (image-text baseline, ord→frame) · multi-frame (video-text, mean over 8)
- **Metrics:** R@1 / R@5 / R@10 · mAP · nDCG@10 · DCG@10 · MRR · MAP@10 · HITS@1
- **Leakage control:** video-level splits; source-stratified (`video` vs `others*`); perceptual pHash dedup

---

## Repository Structure

```
.
├── README.md
├── LICENSE
├── CITATION.cff
├── AGENTS.md                          # full pipeline & Kaggle execution spec
├── analysis/                          # pipeline-generation scripts & Kaggle-ready NBs
│   ├── _build_pipeline_notebooks.py   # generates 01/02/02a/02b notebooks
│   ├── _patch_*.py  _fix_*.py         # reproducibility patches
│   ├── 01_eda_embeddings_baselines.ipynb
│   ├── 02_aggregation_finetuning_eval.ipynb
│   ├── 02a_aggregation_comparison.ipynb
│   ├── 02b_finetuning_eval.ipynb
│   └── full_analysis.ipynb
├── kaggle_notebooks/                  # 12 numbered experiments (notebooks + outputs/)
│   ├── 01_dataset_assembly_and_quality_audit/
│   ├── 02_video_stats_categories_and_linguistics/
│   ├── 03_siglip2_embedding_extraction_and_baseline/
│   ├── 04_siglip2_aggregation_bakeoff_and_cache/
│   ├── 05_siglip2_trainable_aggregation_and_lora_setup/
│   ├── 06_clip4clip_xlm_roberta_pipeline_prototype/
│   ├── 07_distilbert_transformer_temporal_prototype/
│   ├── 08_multilingual_clip4clip_projection_layers/
│   ├── 09_mclip_temporal_transformer_architecture/
│   ├── 10_siglip2_advanced_aggregations_and_lora_finetuning/
│   ├── 11_xclip_cfct_cross_frame_communication_transformer/
│   ├── 12_clip4clip_mclip_meanp_baseline_and_finetuning/
│   ├── ALL_EXPERIMENTS_RESULTS_AND_LEADERBOARD.md   # 277-row unified leaderboard
│   └── MODELS_AND_METHODS_COMPENDIUM.md             # encoders · aggregators · losses
├── scripts/                           # standalone training (DDP, 2×3080Ti, etc.)
│   ├── clip4clip_mclip_v2.py / v3.py
│   ├── xclip_mclip_v2.py / v3.py
│   ├── train_ddp.py  precompute_frames.py  ...
│   └── clip4clip_finetune_2x3080ti.ipynb
├── dataset/                           # canonical tables (videos excluded via .gitignore)
│   └── analysis_outputs/
│       ├── master_dataset.csv         # 4,246 pairs — canonical dataset
│       ├── video_metadata.csv
│       ├── split_ids.csv
│       ├── video_master.csv
│       └── figures/
└── .opencode/                         # opencode skills (kaggle, hf-cli)
```

> **Note on large files:** Raw videos (851 × mp4), HF caches, and `*.pt/*.npy` weights are **not committed** (see [`.gitignore`](.gitignore)). Reproduce via Kaggle datasets / `hf download`; host released weights via **GitHub Releases** or **Hugging Face Hub**, not Git.

---

## Quick Start

### 1) Environment

```bash
# Python 3.12+ recommended (Kaggle uses 3.12)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate bitsandbytes opencv-python scikit-learn seaborn tqdm pandas numpy
# optional:
pip install open_clip_torch imagehash
```

### 2) Data

**Option A — Local (if you have `dataset/annotated/`):**

```
dataset/
  annotated/
    english.csv
    nepali.csv
    unique_videos/*.mp4   # 851 clips (not committed)
  analysis_outputs/
    master_dataset.csv    # canonical 4,246 pairs
```

**Option B — Kaggle (recommended, no local videos needed):**

Attach both Kaggle datasets to your notebook:

| Dataset | Mount path | Contents |
|---|---|---|
| `final-retrival` | `/kaggle/input/datasets/shivramsaud/final-retrival/outputs/` | `master_dataset.csv` |
| `video-clip` | `/kaggle/input/datasets/shivramsaud/video-clip/annotated/` | `unique_videos/*.mp4` |

Notebooks auto-detect Kaggle vs local via:

```python
KAGGLE_CAPTIONS = "/kaggle/input/datasets/shivramsaud/final-retrival/outputs"
KAGGLE_VIDEOS   = "/kaggle/input/datasets/shivramsaud/video-clip/annotated"
LOCAL_FALLBACK  = "dataset"
```

### 3) Run

```bash
# Regenerate Kaggle-ready notebooks from templates (optional)
python analysis/_build_pipeline_notebooks.py

# Or open any experiment directly:
# kaggle_notebooks/03_siglip2_embedding_extraction_and_baseline/03_siglip2_embedding_extraction_and_baseline.ipynb
# kaggle_notebooks/05_siglip2_trainable_aggregation_and_lora_setup/...
```

### 4) opencode (agent workflow)

This repo ships with [opencode](https://opencode.ai) skills:

```bash
# kaggle skill — push / monitor / download
npx opencode skill kaggle          # see .opencode/skills/kaggle/SKILL.md

# Hugging Face Hub CLI
hf download google/siglip2-so400m-patch14-384 --local-dir ./hf_data/siglip2
hf auth login                      # for gated models
```

See [`.opencode/skills/`](.opencode/skills/) and [`opencode.json`](opencode.json).

---

## Kaggle Execution

Two parallel T4 (16 GB) accounts, **9 h each = 18 h total**. Every notebook checkpoint-resumes.

**Account 1 — T2V (NB1 → NB2a):**

1. Upload `analysis/01_eda_embeddings_baselines.ipynb` → attach both datasets → GPU T4 → Run (produces `siglip2_frame_embs.pt`, `siglip2_text_*_embs.pt`, `baseline_results.csv`)
2. Download `/kaggle/working/outputs/` → re-upload as dataset `nb1-outputs`
3. Upload `analysis/02a_aggregation_comparison.ipynb` (T2V) → attach `nb1-outputs` + both datasets → Run → `agg_t2v_comparison.csv`, `finetune_t2v_results.csv`

**Account 2 — V2T (NB1 → NB2b):** same NB1, then `02b_finetuning_eval.ipynb` (V2T) → `agg_v2t_comparison.csv`, `finetune_v2t_results.csv`

Full cell-by-cell execution order, VRAM formulae, and incremental-save guarantees: see [`AGENTS.md`](AGENTS.md).

---

## Evaluation

```python
# Core retrieval engine (cosine similarity, batched, GPU)
from analysis.metrics import eval_t2v, eval_v2t  # or inline in notebooks

# Video-level split (never caption-level — prevents leakage)
all_videos = sorted(master_valid["video_filename"].unique())
np.random.seed(42)
shuffled = all_videos.copy(); np.random.shuffle(shuffled)
n_val = max(1, int(len(shuffled) * 0.15))
val_videos, train_videos = set(shuffled[:n_val]), set(shuffled[n_val:])

# Gallery construction
# per-caption frame:  ord * (T-1) // (n_caps-1)  (or T//2 if n_caps==1)
# multi-frame:        L2(mean_t f_t)  (T=8 uniform)
```

Metrics reported: **R@1 · R@5 · R@10 · mAP · nDCG@10 · DCG@10 · MRR · MAP@10 · HITS@1**, in both **T2V** and **V2T** directions, for **EN / NE / BI-mean / BI-max**.

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{saud2026bilingualvtr,
  title     = {Bilingual Video-Text Retrieval for Nepali-English: SigLIP2, CLIP4Clip and X-CLIP Benchmark},
  author    = {Saud, Shivram},
  booktitle = {REGICON},
  year      = {2026},
  note      = {4,246 bilingual pairs, 750 videos, 277 configurations}
}
```

Also cite the backbone models:

```bibtex
@inproceedings{zhai2023siglip, title={Sigmoid Loss for Language Image Pre-Training}, author={Zhai et al.}, booktitle={ICCV}, year={2023}}
@inproceedings{luo2022clip4clip, title={CLIP4Clip: An Empirical Study of CLIP for End-to-End Video Clip Retrieval}, author={Luo et al.}, booktitle={Neurocomputing}, year={2022}}
@inproceedings{carlssson2022mclip, title={Multilingual CLIP}, author={Carlsson et al.}, year={2022}}
```

See [`CITATION.cff`](CITATION.cff) for machine-readable metadata.

---

## Acknowledgements

- **REGICON** reviewers and dataset contributors.
- Google SigLIP2, OpenAI CLIP, and M-CLIP authors for open checkpoints.
- Kaggle for T4 compute.

---

<p align="center">
<sub>Built with rigor for low-resource retrieval. PRs welcome — see <a href="./CONTRIBUTING.md">CONTRIBUTING.md</a>.</sub>
</p>
