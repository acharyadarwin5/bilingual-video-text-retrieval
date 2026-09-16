# -*- coding: utf-8 -*-
"""
Split NB2 into NB2a (aggregation) + NB2b (finetuning + final eval).
Both load NB1 embeddings (no extraction from scratch).
NB2b uses video-level train/val split.
"""
import json, sys, os
import copy
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

def load_nb(name):
    p = os.path.join(DIR, name)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f), p

def save_nb(nb, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

def make_md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def make_code_cell(lines):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}

# Load original NB2
nb2, _ = load_nb("02_aggregation_finetuning_eval.ipynb")

# ═══════════════════════════════════════════════════════════════
# NB2a: Aggregation Comparison (Account 1)
# ═══════════════════════════════════════════════════════════════
print("=== BUILDING NB2a (Aggregation Comparison) ===")

nb2a_cells = []

# Cell 0: Imports
nb2a_cells.append(nb2["cells"][0])  # imports

# Cell 1: Markdown header
nb2a_cells.append(make_md_cell(
    "# Notebook 2a -- Aggregation Method Comparison\n\n"
    "**Part 1 of 2**: Compares all video-text aggregation methods on frozen SigLIP2 embeddings.\n"
    "Runs on Account 1 in parallel with NB2b.\n\n"
    "**Inputs**: NB1 outputs (`siglip2_frame_embs.pt`, `siglip2_text_*_embs.pt`, `master_dataset.csv`)\n"
    "**Outputs**: `aggregation_comparison.csv` — all method metrics (T2V + V2T)"
))

# Cell 2: Path setup
nb2a_cells.append(make_md_cell("## 1. Setup & Load Cached Embeddings"))
nb2a_cells.append(nb2["cells"][3])  # path setup
nb2a_cells.append(nb2["cells"][4])  # GPU setup

# Cell 5: Load embeddings (FIXED: no extraction from scratch)
LOAD_EMBED_CELL = [
    '# -- load cached embeddings from NB1 --\n',
    'MASTER_CSV_PATH = MASTER_CSV\n',
    'FRAME_EMB    = os.path.join(OUTPUT_DIR, "siglip2_frame_embs.pt")\n',
    'FRAME_IDS    = os.path.join(OUTPUT_DIR, "siglip2_frame_ids.json")\n',
    'TEXT_EN_EMB  = os.path.join(OUTPUT_DIR, "siglip2_text_en_embs.pt")\n',
    'TEXT_NE_EMB  = os.path.join(OUTPUT_DIR, "siglip2_text_ne_embs.pt")\n',
    '\n',
    'assert all(os.path.exists(f) for f in [MASTER_CSV_PATH, FRAME_EMB, FRAME_IDS, TEXT_EN_EMB, TEXT_NE_EMB]), \\\n',
    '    "NB1 outputs not found! Run NB1 first and upload outputs as a Kaggle dataset."\n',
    '\n',
    'master     = pd.read_csv(MASTER_CSV_PATH)\n',
    'frame_embs = torch.load(FRAME_EMB, map_location="cpu")\n',
    'frame_ids  = json.load(open(FRAME_IDS))\n',
    'text_en    = torch.load(TEXT_EN_EMB, map_location="cpu")\n',
    'text_ne    = torch.load(TEXT_NE_EMB, map_location="cpu")\n',
    '\n',
    'print(f"Loaded: {len(master):,} caption pairs, {len(frame_ids)} videos")\n',
    'print(f"  Frame embeddings: {frame_embs.shape}")\n',
    'print(f"  Text EN: {text_en.shape}, Text NE: {text_ne.shape}")',
]
nb2a_cells.append(make_code_cell(LOAD_EMBED_CELL))

# Cell 6: Build index structures
nb2a_cells.append(nb2["cells"][6])

# Cell 7: Metrics
nb2a_cells.append(nb2["cells"][7])

# Cells 8-11: Aggregation methods + evaluation + comparison table
nb2a_cells.append(make_md_cell("## 2. Aggregation Method Comparison"))
nb2a_cells.append(nb2["cells"][9])   # aggregation methods
nb2a_cells.append(nb2["cells"][10])  # evaluate all methods
nb2a_cells.append(nb2["cells"][11])  # comparison table

nb2a = {"cells": nb2a_cells, "metadata": nb2["metadata"], "nbformat": nb2["nbformat"], "nbformat_minor": nb2["nbformat_minor"]}
save_nb(nb2a, os.path.join(DIR, "02a_aggregation_comparison.ipynb"))
print(f"  Saved NB2a: {len(nb2a_cells)} cells")


# ═══════════════════════════════════════════════════════════════
# NB2b: Fine-tuning + Final Eval (Account 2)
# ═══════════════════════════════════════════════════════════════
print("\n=== BUILDING NB2b (Fine-tuning + Final Eval) ===")

nb2b_cells = []

# Cell 0: Imports
nb2b_cells.append(nb2["cells"][0])

# Cell 1: Markdown header
nb2b_cells.append(make_md_cell(
    "# Notebook 2b -- Fine-tuning, Final Evaluation & Cross-lingual\n\n"
    "**Part 2 of 2**: LoRA fine-tuning + comprehensive evaluation.\n"
    "Runs on Account 2 in parallel with NB2a.\n\n"
    "**Inputs**: NB1 outputs (`siglip2_frame_embs.pt`, `siglip2_text_*_embs.pt`, `master_dataset.csv`)\n"
    "**Outputs**: `finetune_results.csv`, `cross_lingual_results.csv`, `final_results.csv`\n\n"
    "**Train/Val Split**: Video-level (no caption from same video in both sets)"
))

# Cell 2: Setup
nb2b_cells.append(make_md_cell("## 1. Setup & Load Embeddings"))
nb2b_cells.append(nb2["cells"][3])  # path setup
nb2b_cells.append(nb2["cells"][4])  # GPU setup

# Cell 5: Load embeddings (same as NB2a)
nb2b_cells.append(make_code_cell(LOAD_EMBED_CELL))

# Cell 6: Build index structures + VIDEO-LEVEL train/val split
VIDEO_SPLIT_CELL = [
    '# \u2500\u2500 build index structures + video-level train/val split \u2500\u2500\n',
    'frame_ids = json.load(open(FRAME_IDS_FILE if os.path.exists(FRAME_IDS_FILE) else os.path.join(OUTPUT_DIR, "siglip2_frame_ids.json")))\n',
    'vid_lookup = {v: i for i, v in enumerate(frame_ids)}\n',
    '\n',
    'master_valid = master[master["video_filename"].isin(vid_lookup)].reset_index(drop=True)\n',
    'vid_indices = np.array([vid_lookup[v] for v in master_valid["video_filename"]])\n',
    '\n',
    'unique_vids = np.unique(vid_indices)\n',
    '\n',
    '# VIDEO-LEVEL train/val split (prevents caption leakage across sets)\n',
    'all_videos = sorted(master_valid["video_filename"].unique())\n',
    'np.random.seed(42)\n',
    'shuffled = all_videos.copy()\n',
    'np.random.shuffle(shuffled)\n',
    'n_val = max(1, int(len(shuffled) * 0.15))\n',
    'val_videos = set(shuffled[:n_val])\n',
    'train_videos = set(shuffled[n_val:])\n',
    '\n',
    'train_mask = master_valid["video_filename"].isin(train_videos)\n',
    'val_mask   = master_valid["video_valid"].isin(val_videos) if "video_valid" in master_valid.columns else master_valid["video_filename"].isin(val_videos)\n',
    '\n',
    'print(f"Gallery: {len(unique_vids)} unique videos")\n',
    'print(f"  Train videos: {len(train_videos)} | Val videos: {len(val_videos)}")\n',
    'print(f"  Train captions: {train_mask.sum()} | Val captions: {val_mask.sum()}")\n',
    'print(f"  (No video appears in both train and val)")',
]
nb2b_cells.append(make_code_cell(VIDEO_SPLIT_CELL))

# Cell 7: Metrics
nb2b_cells.append(nb2["cells"][7])

# Cells 8+: Fine-tuning section
nb2b_cells.append(make_md_cell("## 2. Dynamic VRAM Allocation & LoRA Configuration"))
nb2b_cells.append(nb2["cells"][13])  # compute_training_config

nb2b_cells.append(make_md_cell("## 3. Fine-tuning with LoRA"))
nb2b_cells.append(nb2["cells"][15])  # check remaining time
nb2b_cells.append(nb2["cells"][16])  # LoRA implementation
nb2b_cells.append(nb2["cells"][17])  # train_and_eval

# Cell: Run configs (with video-level split)
RUN_CONFIGS_CELL = [
    '# -- run selected configs (with full metric saving) --\n',
    'ft_results = []\n',
    'FT_CSV = os.path.join(OUTPUT_DIR, "finetune_results.csv")\n',
    '\n',
    'if os.path.exists(FT_CSV):\n',
    '    ft_df_saved = pd.read_csv(FT_CSV)\n',
    '    for _, row in ft_df_saved.iterrows():\n',
    '        ft_results.append(row.to_dict())\n',
    '    print(f"Resuming: {len(ft_results)} configs already completed")\n',
    '\n',
    'done_configs = {r.get("config", "") for r in ft_results}\n',
    '\n',
    'configs_to_run = ["EN-only", "NE-only", "Bilingual"]\n',
    'for cfg_name in configs_to_run:\n',
    '    if cfg_name in done_configs:\n',
    '        print(f"Skipping {cfg_name} (already done)")\n',
    '        continue\n',
    '    if cfg_name == "EN-only":\n',
    '        result = train_and_eval("EN-only", text_en, gallery_to_query, config)\n',
    '    elif cfg_name == "NE-only":\n',
    '        result = train_and_eval("NE-only", text_ne, gallery_to_query, config)\n',
    '    elif cfg_name == "Bilingual":\n',
    '        result = train_and_eval("Bilingual", text_en, gallery_to_query, config)\n',
    '    ft_results.append(result)\n',
    '    ft_save = [{k: v for k, v in r.items() if k != "state"} for r in ft_results]\n',
    '    pd.DataFrame(ft_save).to_csv(FT_CSV, index=False)\n',
    '    time_report(f"finetune {cfg_name}")\n',
    '    if remaining_hours() < 0.5:\n',
    '        print("Time nearly up -- skipping remaining configs")\n',
    '        break',
]
nb2b_cells.append(make_code_cell(RUN_CONFIGS_CELL))

# Cell: Final evaluation
nb2b_cells.append(make_md_cell("## 4. Final Evaluation & Paper Tables"))
nb2b_cells.append(nb2["cells"][20])  # combine all results

# Cell: Cross-lingual
nb2b_cells.append(nb2["cells"][21])  # cross-lingual evaluation

# Cell: Paper figures
nb2b_cells.append(nb2["cells"][22])  # paper figures

nb2b = {"cells": nb2b_cells, "metadata": nb2["metadata"], "nbformat": nb2["nbformat"], "nbformat_minor": nb2["nbformat_minor"]}
save_nb(nb2b, os.path.join(DIR, "02b_finetuning_eval.ipynb"))
print(f"  Saved NB2b: {len(nb2b_cells)} cells")


# ═══════════════════════════════════════════════════════════════
# VALIDATE BOTH
# ═══════════════════════════════════════════════════════════════
print("\n=== VALIDATING ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    errors = 0
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        lines = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
        stripped = "\n".join(lines)
        try:
            compile(stripped, f"{name}_cell{idx}", "exec")
        except SyntaxError as e:
            errors += 1
            print(f"  SYNTAX ERROR {name} cell {idx}: {e}")
    if errors == 0:
        print(f"  {name}: all code cells PASS syntax check")
    else:
        print(f"  {name}: {errors} SYNTAX ERRORS")

print("\nDone! NB2a and NB2b created.")
