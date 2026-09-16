# -*- coding: utf-8 -*-
"""Fix NB1: add missing function definitions to cell 27, remove duplicate cell 29."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

nb1_path = "D:/t2v_v2t/analysis/01_eda_embeddings_baselines.ipynb"
with open(nb1_path, "r", encoding="utf-8") as f:
    nb1 = json.load(f)

# Fix cell 27: add extract_frames_vmae2 and encode_video_frames definitions
cell27_lines = [
    'if DEVICE == "cpu":\n',
    '    print("WARNING: No GPU available. Skipping embedding extraction.")\n',
    '    print("If you have pre-computed embeddings, place them in OUTPUT_DIR.")\n',
    'else:\n',
    '    from transformers import AutoModel, AutoProcessor\n',
    '    from PIL import Image\n',
    '    import cv2\n',
    '\n',
    '    SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"\n',
    '\n',
    '    print(f"Loading SigLIP2: {SIGLIP2_MODEL}")\n',
    '    processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL)\n',
    '    siglip2 = AutoModel.from_pretrained(SIGLIP2_MODEL).to(DEVICE).eval()\n',
    '    print(f"Model loaded on {DEVICE}")\n',
    '\n',
    '    # SigLIP2 has separate vision and text encoders\n',
    '    vision_encoder = siglip2.vision_model\n',
    '    text_encoder   = siglip2.text_model\n',
    '    # get embed dims from model config (official HF method)\n',
    '    vision_dim = siglip2.config.vision_config.hidden_size\n',
    '    text_dim   = siglip2.config.text_config.hidden_size\n',
    '    print(f"Vision dim: {vision_dim} | Text dim: {text_dim}")\n',
    '\n',
    '    IMG_SIZE = 384\n',
    '    MAX_TEXT_LEN = 64\n',
    '\n',
    '    def extract_frames_vmae2(video_path, n_frames=8):\n',
    '        """Extract frames from video using VideoMAE2-style uniform sampling."""\n',
    '        cap = cv2.VideoCapture(video_path)\n',
    '        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))\n',
    '        if total_frames < 1:\n',
    '            cap.release()\n',
    '            return None\n',
    '        indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)\n',
    '        frames = []\n',
    '        for idx in indices:\n',
    '            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)\n',
    '            ok, frame = cap.read()\n',
    '            if not ok:\n',
    '                continue\n',
    '            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)\n',
    '            frame = Image.fromarray(frame).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)\n',
    '            frames.append(frame)\n',
    '        cap.release()\n',
    '        if len(frames) < n_frames // 2:\n',
    '            return None\n',
    '        return frames\n',
    '\n',
    '    def encode_video_frames(frames):\n',
    '        """Encode a list of PIL Image frames into per-frame embeddings."""\n',
    '        inputs = processor(images=frames, return_tensors="pt").to(DEVICE)\n',
    '        with torch.no_grad():\n',
    '            out = vision_encoder(**inputs)\n',
    '        return out.last_hidden_state[:, 0].cpu()  # CLS token per frame\n',
    '\n',
    '    def encode_texts(texts):\n',
    '        """Encode a list of text strings into embeddings."""\n',
    '        all_embs = []\n',
    '        for i in range(0, len(texts), 64):\n',
    '            batch = texts[i:i+64]\n',
    '            toks = tokenizer(batch, padding=True, truncation=True,\n',
    '                             max_length=MAX_TEXT_LEN, return_tensors="pt").to(DEVICE)\n',
    '            with torch.no_grad():\n',
    '                out = text_encoder(**toks)\n',
    '            all_embs.append(out.last_hidden_state[:, 0].cpu())\n',
    '        return torch.cat(all_embs, dim=0)\n',
    '\n',
    '    from transformers import AutoTokenizer\n',
    '    tokenizer = AutoTokenizer.from_pretrained(SIGLIP2_MODEL)\n',
]

nb1["cells"][27]["source"] = cell27_lines
print("Fixed cell 27: added extract_frames_vmae2, encode_video_frames, encode_texts")

# Remove duplicate cell 29 (old frame extraction)
# Find and remove it
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "# \u2500\u2500 extract frame embeddings \u2500\u2500" in src and "FRAME_EMB_FILE" in src:
            # This is the old duplicate cell - remove it
            if i == 29:
                del nb1["cells"][i]
                print(f"Removed duplicate cell at index {i}")
                break

with open(nb1_path, "w", encoding="utf-8") as f:
    json.dump(nb1, f, indent=1, ensure_ascii=False)

# Validate
print("\n=== VALIDATING ===")
errors = 0
for idx, c in enumerate(nb1["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    lines = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
    stripped = "\n".join(lines)
    try:
        compile(stripped, f"NB1_cell{idx}", "exec")
    except SyntaxError as e:
        errors += 1
        print(f"  SYNTAX ERROR cell {idx}: {e}")
if errors == 0:
    print("  NB1: all code cells PASS syntax check")
else:
    print(f"  NB1: {errors} SYNTAX ERRORS")

# Verify functions are defined
print("\n=== VERIFY FUNCTIONS ===")
with open(nb1_path, "r", encoding="utf-8") as f:
    nb1 = json.load(f)
all_defs = set()
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    import re
    for m in re.finditer(r"def\s+(\w+)", src):
        all_defs.add(m.group(1))
print(f"  Defined functions: {sorted(all_defs)}")
for fn in ["extract_frames_vmae2", "encode_video_frames", "encode_texts"]:
    status = "FOUND" if fn in all_defs else "MISSING"
    print(f"  {fn}: {status}")
