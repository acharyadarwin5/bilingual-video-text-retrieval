# -*- coding: utf-8 -*-
"""Patch NB1 + NB2 to handle two separate Kaggle dataset roots:
  - CAPTIONS_ROOT: /kaggle/input/datasets/shivramsaud/final-retrival/outputs/
      -> master_dataset.csv lives here
  - VIDEOS_ROOT:   /kaggle/input/datasets/shivramsaud/video-clip/annotated/
      -> unique_videos/ folder lives here
  Local: D:/t2v_v2t/dataset/analysis_outputs/ + D:/t2v_v2t/dataset/annotated/
"""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

# ── Shared path setup block (used in both notebooks) ──
PATH_SETUP_LINES = [
    "# === PATH SETUP ===\n",
    "# Two separate Kaggle datasets:\n",
    "#   CAPTIONS_ROOT -> master_dataset.csv (text/captions)\n",
    "#   VIDEOS_ROOT   -> unique_videos/     (video files)\n",
    "\n",
    "KAGGLE_CAPTIONS = \"/kaggle/input/datasets/shivramsaud/final-retrival/outputs\"\n",
    "KAGGLE_VIDEOS   = \"/kaggle/input/datasets/shivramsaud/video-clip/annotated\"\n",
    "LOCAL_FALLBACK  = \"D:/t2v_v2t/dataset\"\n",
    "\n",
    "if os.path.isdir(KAGGLE_CAPTIONS):\n",
    "    CAPTIONS_ROOT = KAGGLE_CAPTIONS\n",
    "    VIDEOS_ROOT   = KAGGLE_VIDEOS\n",
    "else:\n",
    "    CAPTIONS_ROOT = os.path.join(LOCAL_FALLBACK, \"analysis_outputs\")\n",
    "    VIDEOS_ROOT   = os.path.join(LOCAL_FALLBACK, \"annotated\")\n",
    "\n",
    "OUTPUT_DIR = \"/kaggle/working/outputs\" if os.path.isdir(KAGGLE_CAPTIONS) else os.path.join(LOCAL_FALLBACK, \"pipeline_outputs\")\n",
    "FIG_DIR    = os.path.join(OUTPUT_DIR, \"figures\")\n",
    "os.makedirs(OUTPUT_DIR, exist_ok=True)\n",
    "os.makedirs(FIG_DIR, exist_ok=True)\n",
    "\n",
    "# Master CSV (single source of truth)\n",
    "MASTER_CSV = os.path.join(CAPTIONS_ROOT, \"master_dataset.csv\")\n",
    "if not os.path.exists(MASTER_CSV):\n",
    "    # fallback: also check parent dir\n",
    "    _alt = os.path.join(os.path.dirname(CAPTIONS_ROOT), \"master_dataset.csv\")\n",
    "    if os.path.exists(_alt): MASTER_CSV = _alt\n",
    "assert os.path.exists(MASTER_CSV), f\"master_dataset.csv not found at {MASTER_CSV}\"\n",
    "\n",
    "# Video directory\n",
    "VIDEO_DIR = os.path.join(VIDEOS_ROOT, \"unique_videos\")\n",
    "if not os.path.isdir(VIDEO_DIR):\n",
    "    # fallback: try root itself\n",
    "    if os.path.isdir(VIDEOS_ROOT) and any(f.endswith('.mp4') for f in os.listdir(VIDEOS_ROOT)):\n",
    "        VIDEO_DIR = VIDEOS_ROOT\n",
    "assert os.path.isdir(VIDEO_DIR), f\"Video directory not found at {VIDEO_DIR}\"\n",
    "\n",
    "print(f\"CAPTIONS_ROOT = {CAPTIONS_ROOT}\")\n",
    "print(f\"VIDEOS_ROOT   = {VIDEOS_ROOT}\")\n",
    "print(f\"OUTPUT_DIR    = {OUTPUT_DIR}\")\n",
    "print(f\"VIDEO_DIR     = {VIDEO_DIR}\")\n",
    "print(f\"MASTER_CSV    = {MASTER_CSV}\")\n",
    "print(f\"Videos found  : {len(os.listdir(VIDEO_DIR))}\")\n",
]


def load_nb(name):
    p = os.path.join(DIR, name)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f), p

def save_nb(nb, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

def get_code(nb, idx):
    c = nb["cells"][idx]
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]

def set_code(nb, idx, lines):
    nb["cells"][idx]["source"] = lines


# ╔══════════════════════════════════════════════════════════════╗
# ║  PATCH NB1                                                   ║
# ╚══════════════════════════════════════════════════════════════╝
print("=== PATCHING NB1 ===")
nb1, path1 = load_nb("01_eda_embeddings_baselines.ipynb")

# Find the cell that sets ROOT/DATA_ROOT and replace it
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb1, i)
    if "DATA_ROOT" in src and ("MASTER_CSV" in src or "VIDEO_DIR" in src):
        set_code(nb1, i, PATH_SETUP_LINES)
        print(f"  Replaced path setup at cell {i}")
        break

save_nb(nb1, path1)
print(f"NB1 saved: {path1}")


# ╔══════════════════════════════════════════════════════════════╗
# ║  PATCH NB2                                                   ║
# ╚══════════════════════════════════════════════════════════════╝
print("\n=== PATCHING NB2 ===")
nb2, path2 = load_nb("02_aggregation_finetuning_eval.ipynb")

# Find the cell that sets ROOT/DATA_ROOT and replace it
for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb2, i)
    if "DATA_ROOT" in src and "OUTPUT_DIR" in src:
        set_code(nb2, i, PATH_SETUP_LINES)
        print(f"  Replaced path setup at cell {i}")
        break

save_nb(nb2, path2)
print(f"NB2 saved: {path2}")


# ╔══════════════════════════════════════════════════════════════╗
# ║  Also fix NB2 self-contained fallback path lookup            ║
# ╚══════════════════════════════════════════════════════════════╝
print("\n=== PATCHING NB2 self-contained fallback ===")
nb2, _ = load_nb("02_aggregation_finetuning_eval.ipynb")

for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb2, i)
    if "# -- load cached embeddings (or extract if missing)" in src:
        new_lines = [
            '# -- load cached embeddings (or extract if missing) --\n',
            '# This makes NB2 self-contained -- can run without NB1!\n',
            'MASTER_CSV_PATH = MASTER_CSV  # from path setup cell\n',
            'FRAME_EMB    = os.path.join(OUTPUT_DIR, "siglip2_frame_embs.pt")\n',
            'FRAME_IDS    = os.path.join(OUTPUT_DIR, "siglip2_frame_ids.json")\n',
            'TEXT_EN_EMB  = os.path.join(OUTPUT_DIR, "siglip2_text_en_embs.pt")\n',
            'TEXT_NE_EMB  = os.path.join(OUTPUT_DIR, "siglip2_text_ne_embs.pt")\n',
            '\n',
            'all_cached = all(os.path.exists(f) for f in [MASTER_CSV_PATH, FRAME_EMB, FRAME_IDS, TEXT_EN_EMB, TEXT_NE_EMB])\n',
            '\n',
            'if all_cached:\n',
            '    print("All cached embeddings found -- loading")\n',
            '    master     = pd.read_csv(MASTER_CSV_PATH)\n',
            '    frame_embs = torch.load(FRAME_EMB, map_location="cpu")\n',
            '    frame_ids  = json.load(open(FRAME_IDS))\n',
            '    text_en    = torch.load(TEXT_EN_EMB, map_location="cpu")\n',
            '    text_ne    = torch.load(TEXT_NE_EMB, map_location="cpu")\n',
            'else:\n',
            '    print("Cached embeddings NOT found -- extracting from scratch (self-contained mode)")\n',
            '    import unicodedata, re\n',
            '    from transformers import AutoModel, AutoProcessor, AutoTokenizer\n',
            '    from PIL import Image\n',
            '    import cv2\n',
            '    from tqdm.auto import tqdm\n',
            '\n',
            '    # load master (from path setup cell)\n',
            '    master = pd.read_csv(MASTER_CSV_PATH)\n',
            '\n',
            '    # load SigLIP2\n',
            '    SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"\n',
            '    print(f"Loading SigLIP2: {SIGLIP2_MODEL}")\n',
            '    processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL)\n',
            '    tokenizer = AutoTokenizer.from_pretrained(SIGLIP2_MODEL)\n',
            '    siglip2 = AutoModel.from_pretrained(SIGLIP2_MODEL).to(DEVICE).eval()\n',
            '    vision_encoder = siglip2.vision_model\n',
            '    text_encoder   = siglip2.text_model\n',
            '    IMG_SIZE = 384; NUM_FRAMES = 8; MAX_TEXT_LEN = 64\n',
            '    print(f"Model loaded on {DEVICE}")\n',
            '\n',
            '    # extract frame embeddings\n',
            '    def extract_frames_vmae2(video_path, n_frames=NUM_FRAMES):\n',
            '        cap = cv2.VideoCapture(video_path)\n',
            '        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))\n',
            '        if total < 1: return None\n',
            '        indices = np.linspace(0, total - 1, n_frames, dtype=int)\n',
            '        frames = []\n',
            '        for idx in indices:\n',
            '            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)\n',
            '            ok, frame = cap.read()\n',
            '            if not ok: continue\n',
            '            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)\n',
            '            frame = Image.fromarray(frame).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)\n',
            '            frames.append(frame)\n',
            '        cap.release()\n',
            '        return frames if len(frames) >= n_frames // 2 else None\n',
            '\n',
            '    def encode_video_frames(frames):\n',
            '        inputs = processor(images=frames, return_tensors="pt").to(DEVICE)\n',
            '        with torch.no_grad():\n',
            '            out = vision_encoder(**inputs)\n',
            '        return out.last_hidden_state[:, 0].cpu()  # CLS per frame\n',
            '\n',
            '    videos = sorted(master["video_filename"].unique())\n',
            '    all_embs, all_ids = [], []\n',
            '    for fn in tqdm(videos, desc="frame embeddings"):\n',
            '        fp = os.path.join(VIDEO_DIR, fn)\n',
            '        if not os.path.exists(fp): continue\n',
            '        frames = extract_frames_vmae2(fp)\n',
            '        if frames is None: continue\n',
            '        feats = encode_video_frames(frames)\n',
            '        all_embs.append(feats.cpu())\n',
            '        all_ids.append(fn)\n',
            '    frame_embs = torch.stack(all_embs)\n',
            '    torch.save(frame_embs, FRAME_EMB)\n',
            '    json.dump(all_ids, open(FRAME_IDS, "w"))\n',
            '    print(f"Extracted: {frame_embs.shape}")\n',
            '\n',
            '    # encode text\n',
            '    def enc_texts(texts):\n',
            '        toks = tokenizer(texts, padding=True, truncation=True,\n',
            '                         max_length=MAX_TEXT_LEN, return_tensors="pt").to(DEVICE)\n',
            '        with torch.no_grad():\n',
            '            out = text_encoder(**toks)\n',
            '        return out.last_hidden_state[:, 0].cpu()\n',
            '\n',
            '    print("Encoding EN captions...")\n',
            '    text_en = enc_texts(master["caption_en"].tolist())\n',
            '    torch.save(text_en, TEXT_EN_EMB)\n',
            '    print("Encoding NE captions...")\n',
            '    text_ne = enc_texts(master["caption_ne"].tolist())\n',
            '    torch.save(text_ne, TEXT_NE_EMB)\n',
            '    del siglip2; torch.cuda.empty_cache()\n',
        ]
        set_code(nb2, i, new_lines)
        print(f"  Fixed self-contained fallback at cell {i}")
        break

save_nb(nb2, path2)
print(f"NB2 saved: {path2}")


# ╔══════════════════════════════════════════════════════════════╗
# ║  VALIDATE BOTH                                               ║
# ╚══════════════════════════════════════════════════════════════╝
print("\n=== VALIDATING ===")
for name, path in [("NB1", path1), ("NB2", path2)]:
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
