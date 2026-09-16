# -*- coding: utf-8 -*-
"""
Rebuild NB2a (T2V) and NB2b (V2T).
Each notebook: all aggregation methods + fine-tuning for ONE direction.
No baseline re-evaluation. Loads NB1 embeddings.
"""
import json, sys, os
import copy
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"
OUT = os.path.join(DIR, "02a_aggregation_comparison.ipynb")
OUT2 = os.path.join(DIR, "02b_finetuning_eval.ipynb")

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code(lines):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}

def code_from_str(s):
    """Create code cell from a multi-line string."""
    lines = s.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    return code(lines)

# ================================================================
# Load original NB2 to extract cell content
# ================================================================
with open(os.path.join(DIR, "02_aggregation_finetuning_eval.ipynb"), "r", encoding="utf-8") as f:
    nb_orig = json.load(f)

cells = nb_orig["cells"]

# Helper to get cell source as string
def cell_src(idx):
    c = cells[idx]
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]

# ================================================================
# NB2a: T2V direction (Account 1)
# ================================================================
print("=== BUILDING NB2a: T2V ===")

nb2a_cells = []

# 0: imports
nb2a_cells.append(cells[0])

# 1: header
nb2a_cells.append(md(
    "# Notebook 2a — Aggregation Methods + Fine-tuning (T2V)\n\n"
    "**Direction: Text-to-Video retrieval** on Account 1.\n"
    "Loads NB1 embeddings. All aggregation methods, frozen + LoRA fine-tuned.\n\n"
    "**Outputs**: `agg_t2v_comparison.csv`, `finetune_t2v_results.csv`"
))

# 2: path setup
nb2a_cells.append(md("## 1. Setup"))
nb2a_cells.append(cells[3])  # path setup
nb2a_cells.append(cells[4])  # GPU setup

# 3: load embeddings (assert NB1 outputs exist, no extraction)
LOAD_EMBED = """\
# -- load cached embeddings from NB1 (must exist) --
MASTER_CSV_PATH = MASTER_CSV
FRAME_EMB  = os.path.join(OUTPUT_DIR, "siglip2_frame_embs.pt")
FRAME_IDS  = os.path.join(OUTPUT_DIR, "siglip2_frame_ids.json")
TEXT_EN_EMB = os.path.join(OUTPUT_DIR, "siglip2_text_en_embs.pt")
TEXT_NE_EMB = os.path.join(OUTPUT_DIR, "siglip2_text_ne_embs.pt")

assert all(os.path.exists(f) for f in [MASTER_CSV_PATH, FRAME_EMB, FRAME_IDS, TEXT_EN_EMB, TEXT_NE_EMB]), \\
    "NB1 outputs not found! Run NB1 first and upload outputs as a Kaggle dataset."

master     = pd.read_csv(MASTER_CSV_PATH)
frame_embs = torch.load(FRAME_EMB, map_location="cpu")
frame_ids  = json.load(open(FRAME_IDS_FILE := FRAME_IDS))
text_en    = torch.load(TEXT_EN_EMB, map_location="cpu")
text_ne    = torch.load(TEXT_NE_EMB, map_location="cpu")

print(f"Loaded: {len(master):,} caption pairs, {len(frame_ids)} videos")
print(f"  Frames: {frame_embs.shape} | EN: {text_en.shape} | NE: {text_ne.shape}")"""
nb2a_cells.append(code_from_str(LOAD_EMBED))

# 4: build index structures
nb2a_cells.append(cells[6])

# 5: metrics
nb2a_cells.append(cells[7])

# 6: aggregation methods
nb2a_cells.append(md("## 2. Aggregation Methods (All)"))
nb2a_cells.append(cells[9])

# 7: evaluate all methods (T2V only, not V2T)
EVAL_T2V_ONLY = """\
# -- evaluate all methods (T2V only) --
import torch.nn.functional as F

AGG_CSV = os.path.join(OUTPUT_DIR, "agg_t2v_comparison.csv")
all_rows = []
completed_methods = set()

if os.path.exists(AGG_CSV):
    existing = pd.read_csv(AGG_CSV)
    all_rows = existing.to_dict("records")
    completed_methods = set(existing["method"].unique())
    print(f"Resuming: {len(completed_methods)} methods already completed")

for name, agg_module in AGG_METHODS.items():
    if name in completed_methods:
        print(f"  Skipping {name} (already done)")
        continue
    agg_module.eval()
    with torch.no_grad():
        vid_gallery = agg_module(frame_embs[unique_vids])
        vid_gallery = F.normalize(vid_gallery, dim=1)

        for lang, text_embs_lang, lang_name in [("en", text_en, "EN"), ("ne", text_ne, "NE")]:
            r = eval_t2v(text_embs_lang, vid_gallery, gallery_to_query)
            r["method"] = name; r["language"] = lang_name; r["task"] = "T2V"
            all_rows.append(r)
            r_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items())
                               if k not in ("method", "language", "task"))
            print(f"{name:20s} | {lang_name} | T2V | {r_str}")

    pd.DataFrame(all_rows).to_csv(AGG_CSV, index=False)
    time_report(name)

print(f"\\nSaved: {AGG_CSV}")
agg_comp_df = pd.read_csv(AGG_CSV)
display_cols = ["method", "language", "task", "R@1", "R@5", "R@10", "mAP", "nDCG@10"]
available = [c for c in display_cols if c in agg_comp_df.columns]
print(agg_comp_df[available].to_string(index=False))"""
nb2a_cells.append(code_from_str(EVAL_T2V_ONLY))

# 8: VRAM allocation
nb2a_cells.append(md("## 3. Dynamic VRAM Allocation & LoRA"))
nb2a_cells.append(cells[13])

# 9: LoRA + train_and_eval
nb2a_cells.append(md("## 4. Fine-tuning (T2V)"))
nb2a_cells.append(cells[15])  # check remaining time
nb2a_cells.append(cells[16])  # LoRA impl

# 10: train_and_eval (modify to accept direction)
TRAIN_T2V = cell_src(17).replace(
    "r = eval_single(text_embs, gallery, gallery_to_query)",
    "r = eval_t2v(text_embs, gallery, gallery_to_query)"
)
nb2a_cells.append(code_from_str(TRAIN_T2V))

# 11: run configs (T2V only)
RUN_T2V = """\
# -- run fine-tuning configs (T2V) --
ft_results = []
FT_CSV = os.path.join(OUTPUT_DIR, "finetune_t2v_results.csv")

if os.path.exists(FT_CSV):
    ft_df_saved = pd.read_csv(FT_CSV)
    for _, row in ft_df_saved.iterrows():
        ft_results.append(row.to_dict())
    print(f"Resuming: {len(ft_results)} configs already completed")

done_configs = {r.get("config", "") for r in ft_results}

configs_to_run = ["EN-only", "NE-only", "Bilingual"]
for cfg_name in configs_to_run:
    if cfg_name in done_configs:
        print(f"Skipping {cfg_name} (already done)")
        continue
    if cfg_name == "EN-only":
        result = train_and_eval("EN-only", text_en, gallery_to_query, config)
    elif cfg_name == "NE-only":
        result = train_and_eval("NE-only", text_ne, gallery_to_query, config)
    elif cfg_name == "Bilingual":
        result = train_and_eval("Bilingual", text_en, gallery_to_query, config)
    ft_results.append(result)
    ft_save = [{k: v for k, v in r.items() if k != "state"} for r in ft_results]
    pd.DataFrame(ft_save).to_csv(FT_CSV, index=False)
    time_report(f"finetune {cfg_name}")
    if remaining_hours() < 0.5:
        print("Time nearly up -- skipping remaining configs")
        break"""
nb2a_cells.append(code_from_str(RUN_T2V))

# 12: combine results
COMBINE_T2V = """\
# ── combine frozen + fine-tuned results (T2V) ──
frozen_df = pd.read_csv(os.path.join(OUTPUT_DIR, "agg_t2v_comparison.csv"))
frozen_df["stage"] = "frozen"

for r in ft_results:
    row = {"method": r["config"], "language": r["config"].split("-")[0].upper(),
           "R@1": r["best_r1"], "stage": "finetuned", "task": "T2V"}
    frozen_df = pd.concat([frozen_df, pd.DataFrame([row])], ignore_index=True)

print("=" * 80)
print("T2V RESULTS (frozen + fine-tuned)")
print("=" * 80)
display_cols = ["method", "language", "stage", "task", "R@1", "R@5", "R@10", "mAP", "nDCG@10", "MRR", "MAP@10", "HITS@1"]
available = [c for c in display_cols if c in frozen_df.columns]
print(frozen_df[available].to_string(index=False))

frozen_df.to_csv(os.path.join(OUTPUT_DIR, "final_t2v_results.csv"), index=False)
print(f"\\nSaved: final_t2v_results.csv")"""
nb2a_cells.append(code_from_str(COMBINE_T2V))

# 13: summary
nb2a_cells.append(md(
    "## 5. Summary\n\n"
    "**Outputs saved to** `OUTPUT_DIR`:\n\n"
    "| File | Description |\n"
    "|------|-------------|\n"
    "| `agg_t2v_comparison.csv` | All aggregation methods, frozen, T2V |\n"
    "| `finetune_t2v_results.csv` | Fine-tuning configs, T2V |\n"
    "| `final_t2v_results.csv` | Combined frozen + fine-tuned, T2V |\n"
    "| `checkpoints/` | Model checkpoints |\n"
    "| `train_log_*.csv` | Training logs |"
))

nb2a = {"cells": nb2a_cells, "metadata": nb_orig["metadata"],
        "nbformat": nb_orig["nbformat"], "nbformat_minor": nb_orig["nbformat_minor"]}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb2a, f, indent=1, ensure_ascii=False)
print(f"  Saved: {OUT} ({len(nb2a_cells)} cells)")


# ================================================================
# NB2b: V2T direction (Account 2)
# ================================================================
print("\n=== BUILDING NB2b: V2T ===")

nb2b_cells = []

# 0: imports
nb2b_cells.append(cells[0])

# 1: header
nb2b_cells.append(md(
    "# Notebook 2b — Aggregation Methods + Fine-tuning (V2T)\n\n"
    "**Direction: Video-to-Text retrieval** on Account 2.\n"
    "Loads NB1 embeddings. All aggregation methods, frozen + LoRA fine-tuned.\n\n"
    "**Outputs**: `agg_v2t_comparison.csv`, `finetune_v2t_results.csv`"
))

# 2: path setup
nb2b_cells.append(md("## 1. Setup"))
nb2b_cells.append(cells[3])  # path setup
nb2b_cells.append(cells[4])  # GPU setup

# 3: load embeddings
nb2b_cells.append(code_from_str(LOAD_EMBED))

# 4: build index structures
nb2b_cells.append(cells[6])

# 5: metrics
nb2b_cells.append(cells[7])

# 6: aggregation methods
nb2b_cells.append(md("## 2. Aggregation Methods (All)"))
nb2b_cells.append(cells[9])

# 7: evaluate all methods (V2T only)
EVAL_V2T_ONLY = """\
# -- evaluate all methods (V2T only) --
import torch.nn.functional as F

AGG_CSV = os.path.join(OUTPUT_DIR, "agg_v2t_comparison.csv")
all_rows = []
completed_methods = set()

if os.path.exists(AGG_CSV):
    existing = pd.read_csv(AGG_CSV)
    all_rows = existing.to_dict("records")
    completed_methods = set(existing["method"].unique())
    print(f"Resuming: {len(completed_methods)} methods already completed")

for name, agg_module in AGG_METHODS.items():
    if name in completed_methods:
        print(f"  Skipping {name} (already done)")
        continue
    agg_module.eval()
    with torch.no_grad():
        vid_gallery = agg_module(frame_embs[unique_vids])
        vid_gallery = F.normalize(vid_gallery, dim=1)

        for lang, text_embs_lang, lang_name in [("en", text_en, "EN"), ("ne", text_ne, "NE")]:
            r = eval_v2t(text_embs_lang, vid_gallery, gallery_to_query)
            r["method"] = name; r["language"] = lang_name; r["task"] = "V2T"
            all_rows.append(r)
            r_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items())
                               if k not in ("method", "language", "task"))
            print(f"{name:20s} | {lang_name} | V2T | {r_str}")

    pd.DataFrame(all_rows).to_csv(AGG_CSV, index=False)
    time_report(name)

print(f"\\nSaved: {AGG_CSV}")
agg_comp_df = pd.read_csv(AGG_CSV)
display_cols = ["method", "language", "task", "R@1", "R@5", "R@10", "mAP", "nDCG@10"]
available = [c for c in display_cols if c in agg_comp_df.columns]
print(agg_comp_df[available].to_string(index=False))"""
nb2b_cells.append(code_from_str(EVAL_V2T_ONLY))

# 8: VRAM allocation
nb2b_cells.append(md("## 3. Dynamic VRAM Allocation & LoRA"))
nb2b_cells.append(cells[13])

# 9: LoRA + train_and_eval (V2T version)
nb2b_cells.append(md("## 4. Fine-tuning (V2T)"))
nb2b_cells.append(cells[15])  # check remaining time
nb2b_cells.append(cells[16])  # LoRA impl

# train_and_eval with V2T eval
TRAIN_V2T = cell_src(17).replace(
    "r = eval_single(text_embs, gallery, gallery_to_query)",
    "r = eval_v2t(text_embs, gallery, gallery_to_query)"
)
nb2b_cells.append(code_from_str(TRAIN_V2T))

# 10: run configs (V2T only)
RUN_V2T = """\
# -- run fine-tuning configs (V2T) --
ft_results = []
FT_CSV = os.path.join(OUTPUT_DIR, "finetune_v2t_results.csv")

if os.path.exists(FT_CSV):
    ft_df_saved = pd.read_csv(FT_CSV)
    for _, row in ft_df_saved.iterrows():
        ft_results.append(row.to_dict())
    print(f"Resuming: {len(ft_results)} configs already completed")

done_configs = {r.get("config", "") for r in ft_results}

configs_to_run = ["EN-only", "NE-only", "Bilingual"]
for cfg_name in configs_to_run:
    if cfg_name in done_configs:
        print(f"Skipping {cfg_name} (already done)")
        continue
    if cfg_name == "EN-only":
        result = train_and_eval("EN-only", text_en, gallery_to_query, config)
    elif cfg_name == "NE-only":
        result = train_and_eval("NE-only", text_ne, gallery_to_query, config)
    elif cfg_name == "Bilingual":
        result = train_and_eval("Bilingual", text_en, gallery_to_query, config)
    ft_results.append(result)
    ft_save = [{k: v for k, v in r.items() if k != "state"} for r in ft_results]
    pd.DataFrame(ft_save).to_csv(FT_CSV, index=False)
    time_report(f"finetune {cfg_name}")
    if remaining_hours() < 0.5:
        print("Time nearly up -- skipping remaining configs")
        break"""
nb2b_cells.append(code_from_str(RUN_V2T))

# 11: combine results
COMBINE_V2T = """\
# ── combine frozen + fine-tuned results (V2T) ──
frozen_df = pd.read_csv(os.path.join(OUTPUT_DIR, "agg_v2t_comparison.csv"))
frozen_df["stage"] = "frozen"

for r in ft_results:
    row = {"method": r["config"], "language": r["config"].split("-")[0].upper(),
           "R@1": r["best_r1"], "stage": "finetuned", "task": "V2T"}
    frozen_df = pd.concat([frozen_df, pd.DataFrame([row])], ignore_index=True)

print("=" * 80)
print("V2T RESULTS (frozen + fine-tuned)")
print("=" * 80)
display_cols = ["method", "language", "stage", "task", "R@1", "R@5", "R@10", "mAP", "nDCG@10", "MRR", "MAP@10", "HITS@1"]
available = [c for c in display_cols if c in frozen_df.columns]
print(frozen_df[available].to_string(index=False))

frozen_df.to_csv(os.path.join(OUTPUT_DIR, "final_v2t_results.csv"), index=False)
print(f"\\nSaved: final_v2t_results.csv")"""
nb2b_cells.append(code_from_str(COMBINE_V2T))

# 12: summary
nb2b_cells.append(md(
    "## 5. Summary\n\n"
    "**Outputs saved to** `OUTPUT_DIR`:\n\n"
    "| File | Description |\n"
    "|------|-------------|\n"
    "| `agg_v2t_comparison.csv` | All aggregation methods, frozen, V2T |\n"
    "| `finetune_v2t_results.csv` | Fine-tuning configs, V2T |\n"
    "| `final_v2t_results.csv` | Combined frozen + fine-tuned, V2T |\n"
    "| `checkpoints/` | Model checkpoints |\n"
    "| `train_log_*.csv` | Training logs |"
))

nb2b = {"cells": nb2b_cells, "metadata": nb_orig["metadata"],
        "nbformat": nb_orig["nbformat"], "nbformat_minor": nb_orig["nbformat_minor"]}

with open(OUT2, "w", encoding="utf-8") as f:
    json.dump(nb2b, f, indent=1, ensure_ascii=False)
print(f"  Saved: {OUT2} ({len(nb2b_cells)} cells)")


# ================================================================
# VALIDATE
# ================================================================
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
        print(f"  {name}: ALL PASS ({len(nb['cells'])} cells)")
    else:
        print(f"  {name}: {errors} ERRORS")

print("\nDone!")
