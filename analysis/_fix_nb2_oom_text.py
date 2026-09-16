# -*- coding: utf-8 -*-
"""Fix NB2 OOM in self-contained fallback: free GPU memory between frame and text encoding."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

nb2_path = "D:/t2v_v2t/analysis/02_aggregation_finetuning_eval.ipynb"
with open(nb2_path, "r", encoding="utf-8") as f:
    nb2 = json.load(f)

NEW_CELL5 = [
    '# -- load cached embeddings (or extract if missing) --\n',
    '# This makes NB2 self-contained -- can run without NB1!\n',
    'import gc\n',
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
    '    master = pd.read_csv(MASTER_CSV_PATH)\n',
    '\n',
    '    SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"\n',
    '    IMG_SIZE = 384; NUM_FRAMES = 8; MAX_TEXT_LEN = 64\n',
    '\n',
    '    # ---- PHASE 1: Extract frame embeddings (vision encoder only) ----\n',
    '    print(f"Loading SigLIP2 vision encoder: {SIGLIP2_MODEL}")\n',
    '    processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL)\n',
    '    siglip2 = AutoModel.from_pretrained(SIGLIP2_MODEL).to(DEVICE).eval()\n',
    '    vision_encoder = siglip2.vision_model\n',
    '    print(f"Model loaded on {DEVICE}")\n',
    '\n',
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
    '        return out.last_hidden_state[:, 0].cpu()\n',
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
    '    print(f"Frame embeddings extracted: {frame_embs.shape}")\n',
    '\n',
    '    # ---- FREE VISION ENCODER before loading text encoder ----\n',
    '    del siglip2, vision_encoder, processor\n',
    '    gc.collect()\n',
    '    torch.cuda.empty_cache()\n',
    '    print("Vision encoder released. GPU memory freed.")\n',
    '\n',
    '    # ---- PHASE 2: Encode text (text encoder only, batched) ----\n',
    '    print(f"Loading SigLIP2 text encoder: {SIGLIP2_MODEL}")\n',
    '    tokenizer = AutoTokenizer.from_pretrained(SIGLIP2_MODEL)\n',
    '    text_model = AutoModel.from_pretrained(SIGLIP2_MODEL).to(DEVICE).eval()\n',
    '    text_encoder = text_model.text_model\n',
    '    print(f"Text encoder loaded on {DEVICE}")\n',
    '\n',
    '    def enc_texts(texts, batch_size=32):\n',
    '        """Encode texts in small batches to avoid OOM."""\n',
    '        all_embs = []\n',
    '        for i in range(0, len(texts), batch_size):\n',
    '            batch = texts[i:i+batch_size]\n',
    '            toks = tokenizer(batch, padding=True, truncation=True,\n',
    '                             max_length=MAX_TEXT_LEN, return_tensors="pt").to(DEVICE)\n',
    '            with torch.no_grad():\n',
    '                out = text_encoder(**toks)\n',
    '            all_embs.append(out.last_hidden_state[:, 0].cpu())\n',
    '            del toks, out\n',
    '            torch.cuda.empty_cache()\n',
    '        return torch.cat(all_embs, dim=0)\n',
    '\n',
    '    print("Encoding EN captions...")\n',
    '    text_en = enc_texts(master["caption_en"].tolist())\n',
    '    torch.save(text_en, TEXT_EN_EMB)\n',
    '    print("Encoding NE captions...")\n',
    '    text_ne = enc_texts(master["caption_ne"].tolist())\n',
    '    torch.save(text_ne, TEXT_NE_EMB)\n',
    '\n',
    '    del text_model, text_encoder, tokenizer\n',
    '    gc.collect()\n',
    '    torch.cuda.empty_cache()\n',
    '    print(f"Text embeddings extracted: EN={text_en.shape}, NE={text_ne.shape}")',
]

nb2["cells"][5]["source"] = NEW_CELL5
print("Fixed cell 5: split vision/text encoding with GPU memory cleanup")

with open(nb2_path, "w", encoding="utf-8") as f:
    json.dump(nb2, f, indent=1, ensure_ascii=False)

# Validate
print("\n=== VALIDATING ===")
errors = 0
for idx, c in enumerate(nb2["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    lines = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
    stripped = "\n".join(lines)
    try:
        compile(stripped, f"NB2_cell{idx}", "exec")
    except SyntaxError as e:
        errors += 1
        print(f"  SYNTAX ERROR cell {idx}: {e}")
if errors == 0:
    print("  NB2: all code cells PASS syntax check")
else:
    print(f"  NB2: {errors} SYNTAX ERRORS")
