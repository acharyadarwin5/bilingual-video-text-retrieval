# -*- coding: utf-8 -*-
"""Fix embedding paths in NB2a and NB2b to use EMBEDDINGS_ROOT."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    
    # Cell 3: path setup - add KAGGLE_EMBEDDINGS
    new_path_setup = """# === PATH SETUP ===
KAGGLE_CAPTIONS   = "/kaggle/input/datasets/shivramsaud/final-retrival/outputs"
KAGGLE_VIDEOS     = "/kaggle/input/datasets/shivramsaud/video-clip/annotated"
KAGGLE_EMBEDDINGS = "/kaggle/input/datasets/shivramsaud/siglip2-embd/outputs"
LOCAL_FALLBACK    = "D:/t2v_v2t/dataset"

if os.path.isdir(KAGGLE_CAPTIONS):
    CAPTIONS_ROOT   = KAGGLE_CAPTIONS
    VIDEOS_ROOT     = KAGGLE_VIDEOS
    EMBEDDINGS_ROOT = KAGGLE_EMBEDDINGS
else:
    CAPTIONS_ROOT   = os.path.join(LOCAL_FALLBACK, "analysis_outputs")
    VIDEOS_ROOT     = os.path.join(LOCAL_FALLBACK, "annotated")
    EMBEDDINGS_ROOT = os.path.join(LOCAL_FALLBACK, "pipeline_outputs")

OUTPUT_DIR = "/kaggle/working/outputs" if os.path.isdir(KAGGLE_CAPTIONS) else os.path.join(LOCAL_FALLBACK, "pipeline_outputs")
FIG_DIR    = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

MASTER_CSV = os.path.join(CAPTIONS_ROOT, "master_dataset.csv")
assert os.path.exists(MASTER_CSV), f"master_dataset.csv not found at {MASTER_CSV}"

VIDEO_DIR = os.path.join(VIDEOS_ROOT, "unique_videos")
if not os.path.isdir(VIDEO_DIR):
    if os.path.isdir(VIDEOS_ROOT) and any(f.endswith(".mp4") for f in os.listdir(VIDEOS_ROOT)):
        VIDEO_DIR = VIDEOS_ROOT
assert os.path.isdir(VIDEO_DIR), f"Video directory not found at {VIDEO_DIR}"

print(f"CAPTIONS_ROOT   = {CAPTIONS_ROOT}")
print(f"VIDEOS_ROOT     = {VIDEOS_ROOT}")
print(f"EMBEDDINGS_ROOT = {EMBEDDINGS_ROOT}")
print(f"OUTPUT_DIR      = {OUTPUT_DIR}")
print(f"VIDEO_DIR       = {VIDEO_DIR}")
print(f"MASTER_CSV      = {MASTER_CSV}")
print(f"Videos found    : {len(os.listdir(VIDEO_DIR))}")"""
    
    lines = new_path_setup.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][3]["source"] = lines
    
    # Cell 5: load embeddings - use EMBEDDINGS_ROOT
    new_load = """# -- load cached embeddings from NB1 (must exist) --
FRAME_EMB  = os.path.join(EMBEDDINGS_ROOT, "siglip2_frame_embs.pt")
FRAME_IDS  = os.path.join(EMBEDDINGS_ROOT, "siglip2_frame_ids.json")
TEXT_EN_EMB = os.path.join(EMBEDDINGS_ROOT, "siglip2_text_en_embs.pt")
TEXT_NE_EMB = os.path.join(EMBEDDINGS_ROOT, "siglip2_text_ne_embs.pt")

assert all(os.path.exists(f) for f in [MASTER_CSV, FRAME_EMB, FRAME_IDS, TEXT_EN_EMB, TEXT_NE_EMB]), \\
    f"NB1 outputs not found in {EMBEDDINGS_ROOT}! Required: .pt + .json files"

master     = pd.read_csv(MASTER_CSV)
frame_embs = torch.load(FRAME_EMB, map_location="cpu")
frame_ids  = json.load(open(FRAME_IDS))
text_en    = torch.load(TEXT_EN_EMB, map_location="cpu")
text_ne    = torch.load(TEXT_NE_EMB, map_location="cpu")

print(f"Loaded: {len(master):,} caption pairs, {len(frame_ids)} videos")
print(f"  Frames: {frame_embs.shape} | EN: {text_en.shape} | NE: {text_ne.shape}")"""
    
    lines = new_load.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][5]["source"] = lines
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Updated: {name}")

# Validate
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
        print(f"  {name}: ALL PASS")

print("\nDone!")
