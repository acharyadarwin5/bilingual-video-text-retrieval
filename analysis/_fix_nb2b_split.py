# -*- coding: utf-8 -*-
"""Fix NB2b cell 6: remove FRAME_IDS_FILE reference."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

nb2b_path = "D:/t2v_v2t/analysis/02b_finetuning_eval.ipynb"
with open(nb2b_path, "r", encoding="utf-8") as f:
    nb2b = json.load(f)

FIXED_CELL6 = [
    '# \u2500\u2500 build index structures + video-level train/val split \u2500\u2500\n',
    'FRAME_IDS_FILE = os.path.join(OUTPUT_DIR, "siglip2_frame_ids.json")\n',
    'frame_ids = json.load(open(FRAME_IDS_FILE))\n',
    'vid_lookup = {v: i for i, v in enumerate(frame_ids)}\n',
    '\n',
    'master_valid = master[master["video_filename"].isin(vid_lookup)].reset_index(drop=True)\n',
    'vid_indices = np.array([vid_lookup[v] for v in master_valid["video_filename"]])\n',
    '\n',
    'unique_vids = np.unique(vid_indices)\n',
    '\n',
    '# VIDEO-LEVEL train/val split (prevents caption leakage across sets)\n',
    '# If a video appears in train, NONE of its captions appear in val\n',
    'all_videos = sorted(master_valid["video_filename"].unique())\n',
    'np.random.seed(42)\n',
    'shuffled = all_videos.copy()\n',
    'np.random.shuffle(shuffled)\n',
    'n_val = max(1, int(len(shuffled) * 0.15))\n',
    'val_videos = set(shuffled[:n_val])\n',
    'train_videos = set(shuffled[n_val:])\n',
    '\n',
    'train_mask = master_valid["video_filename"].isin(train_videos)\n',
    'val_mask   = master_valid["video_filename"].isin(val_videos)\n',
    '\n',
    'print(f"Gallery: {len(unique_vids)} unique videos")\n',
    'print(f"  Train videos: {len(train_videos)} | Val videos: {len(val_videos)}")\n',
    'print(f"  Train captions: {train_mask.sum()} | Val captions: {val_mask.sum()}")\n',
    'print(f"  (No video appears in both train and val)")',
]

nb2b["cells"][6]["source"] = FIXED_CELL6

with open(nb2b_path, "w", encoding="utf-8") as f:
    json.dump(nb2b, f, indent=1, ensure_ascii=False)

# Validate
errors = 0
for idx, c in enumerate(nb2b["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    lines = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
    stripped = "\n".join(lines)
    try:
        compile(stripped, f"NB2b_cell{idx}", "exec")
    except SyntaxError as e:
        errors += 1
        print(f"  SYNTAX ERROR cell {idx}: {e}")
if errors == 0:
    print("  NB2b: all code cells PASS syntax check")
else:
    print(f"  NB2b: {errors} SYNTAX ERRORS")
