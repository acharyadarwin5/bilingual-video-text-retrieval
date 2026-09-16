# -*- coding: utf-8 -*-
"""Fix: total_memoryory → total_memory, and set different paths per account."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

# NB2a paths (Account 1)
PATHS_A = """\
# === PATH SETUP ===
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

# NB2b paths (Account 2) — same input datasets
PATHS_B = PATHS_A  # identical input paths, outputs go to /kaggle/working/outputs

# GPU setup cell (correct version)
GPU_SETUP = """\
if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
    DEVICE   = torch.device("cuda")
else:
    gpu_name = "CPU"; vram_gb = 0; DEVICE = torch.device("cpu")
print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB")
if vram_gb == 0:
    gpu_name = "CPU"; vram_gb = 0
    print("WARNING: No GPU detected. Set accelerator to GPU T4.")"""


for name, paths in [("02a_aggregation_comparison.ipynb", PATHS_A),
                     ("02b_finetuning_eval.ipynb", PATHS_B)]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Fix cell 3: paths
    lines = paths.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][3]["source"] = lines

    # Fix cell 4: GPU setup (total_memoryory → total_memory)
    lines = GPU_SETUP.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][4]["source"] = lines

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
        lines_code = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
        stripped = "\n".join(lines_code)
        try:
            compile(stripped, f"{name}_cell{idx}", "exec")
        except SyntaxError as e:
            errors += 1
            print(f"  SYNTAX ERROR {name} cell {idx}: {e}")
    if errors == 0:
        print(f"  {name}: ALL PASS")

# Verify final state
print("\n=== VERIFY ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    src3 = "".join(nb["cells"][3]["source"])
    src4 = "".join(nb["cells"][4]["source"])
    print(f"{name}:")
    print(f"  total_memoryory in cell4: {'total_memoryory' in src4}")
    print(f"  total_memory in cell4:    {'total_memory' in src4}")
    print(f"  KAGGLE_EMBEDDINGS:        {'siglip2-embd' in src3}")
    print(f"  KAGGLE_CAPTIONS:          {'final-retrival' in src3}")
    print(f"  KAGGLE_VIDEOS:            {'video-clip' in src3}")
