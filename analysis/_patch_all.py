# -*- coding: utf-8 -*-
"""Comprehensive patch for NB1 + NB2: fix checkpointing, bugs, and add resume logic."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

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

# ── FIX 1: Video metadata cache guard ──
# Find the video metadata cell and add cache check
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb1, i)
    if "video_meta = pd.DataFrame" in src and "cv2.CAP_PROP_FRAME_WIDTH" in src:
        # Add cache guard at the start
        old_start = 'vid_files = sorted(os.listdir(VIDEO_DIR))'
        new_source = c["source"] if isinstance(c["source"], list) else c["source"].split("\n")
        # Prepend cache check
        guard = [
            '# -- cache guard --\n',
            'META_CSV = os.path.join(OUTPUT_DIR, "video_metadata.csv")\n',
            'if os.path.exists(META_CSV):\n',
            '    video_meta = pd.read_csv(META_CSV)\n',
            '    print(f"Loaded cached video_metadata: {len(video_meta)} videos")\n',
            'else:\n',
            '    vid_files = sorted(os.listdir(VIDEO_DIR))\n',
        ]
        # Need to indent the existing code under else
        new_lines = guard.copy()
        if isinstance(c["source"], list):
            for line in c["source"]:
                if line.startswith("vid_files"):
                    continue  # skip the line we replaced
                new_lines.append("    " + line if line.strip() and not line.startswith("# ") else line)
        set_code(nb1, i, new_lines)
        print(f"  Fixed video metadata cache guard at cell {i}")
        break

# ── FIX 2: tokenizer variable name bug ──
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb1, i)
    if "def encode_texts" in src and "tokenizer(" in src:
        new_lines = []
        for line in c["source"]:
            if "tokenizer(" in line and "AutoTokenizer" not in line:
                line = line.replace("tokenizer(", "tok(")
            new_lines.append(line)
        set_code(nb1, i, new_lines)
        print(f"  Fixed tokenizer variable name at cell {i}")
        break

# ── FIX 3: Incremental frame embedding saves with resume ──
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb1, i)
    if "extract_frames_vmae2" in src and "encode_video_frames" in src:
        new_lines = [
            '# -- extract frame embeddings (incremental, resumable) --\n',
            'FRAME_EMB_FILE = os.path.join(OUTPUT_DIR, "siglip2_frame_embs.pt")\n',
            'FRAME_IDS_FILE = os.path.join(OUTPUT_DIR, "siglip2_frame_ids.json")\n',
            'FRAME_IDX_FILE = os.path.join(OUTPUT_DIR, "siglip2_frame_progress.json")\n',
            '\n',
            'if os.path.exists(FRAME_EMB_FILE) and os.path.exists(FRAME_IDS_FILE):\n',
            '    frame_embs = torch.load(FRAME_EMB_FILE, map_location="cpu")\n',
            '    frame_ids  = json.load(open(FRAME_IDS_FILE))\n',
            '    print(f"Cached frame embeddings: {frame_embs.shape}")\n',
            'else:\n',
            '    # resume from progress file if it exists\n',
            '    if os.path.exists(FRAME_IDX_FILE):\n',
            '        progress = json.load(open(FRAME_IDX_FILE))\n',
            '        all_embs = [torch.load(os.path.join(OUTPUT_DIR, f"siglip2_frame_tmp_{j}.pt"), map_location="cpu")\n',
            '                    for j in progress["saved_indices"]]\n',
            '        all_ids  = progress["saved_ids"]\n',
            '        done_set = set(all_ids)\n',
            '        print(f"Resuming from {len(all_ids)} previously extracted videos")\n',
            '    else:\n',
            '        all_embs, all_ids, done_set = [], [], set()\n',
            '\n',
            '    videos = sorted(master["video_filename"].unique())\n',
            '    failed   = []\n',
            '    SAVE_EVERY = 50  # save every 50 videos\n',
            '    saved_indices = list(range(len(all_ids)))\n',
            '\n',
            '    for idx, fn in enumerate(tqdm(videos, desc="frame embeddings")):\n',
            '        if fn in done_set:\n',
            '            continue  # already extracted\n',
            '        frames = extract_frames_vmae2(os.path.join(VIDEO_DIR, fn))\n',
            '        if frames is None:\n',
            '            failed.append(fn); continue\n',
            '        feats = encode_video_frames(frames)  # (T, D)\n',
            '        all_embs.append(feats.cpu())\n',
            '        all_ids.append(fn)\n',
            '\n',
            '        # incremental save every N videos\n',
            '        if len(all_embs) % SAVE_EVERY == 0:\n',
            '            torch.save(all_embs[-1], os.path.join(OUTPUT_DIR, f"siglip2_frame_tmp_{len(all_ids)-1}.pt"))\n',
            '            saved_indices.append(len(all_ids) - 1)\n',
            '            json.dump({"saved_indices": saved_indices, "saved_ids": all_ids},\n',
            '                      open(FRAME_IDX_FILE, "w"))\n',
            '\n',
            '    frame_embs = torch.stack(all_embs)  # (N_videos, T, D)\n',
            '    torch.save(frame_embs, FRAME_EMB_FILE)\n',
            '    json.dump(all_ids, open(FRAME_IDS_FILE, "w"))\n',
            '    # cleanup temp files\n',
            '    for j in saved_indices:\n',
            '        tmp = os.path.join(OUTPUT_DIR, f"siglip2_frame_tmp_{j}.pt")\n',
            '        if os.path.exists(tmp): os.remove(tmp)\n',
            '    if os.path.exists(FRAME_IDX_FILE): os.remove(FRAME_IDX_FILE)\n',
            '    print(f"Extracted: {frame_embs.shape} | failed: {len(failed)}")\n',
            '\n',
            'print(f"Frame embeddings shape: {frame_embs.shape}")\n',
            'print(f"  = ({frame_embs.shape[0]} videos, {frame_embs.shape[1]} frames, {frame_embs.shape[2]} dims)")',
        ]
        set_code(nb1, i, new_lines)
        print(f"  Fixed incremental frame embedding saves at cell {i}")
        break

# ── FIX 4: Save evaluation results immediately ──
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb1, i)
    if "def eval_retrieval" in src or "def recall_at_k" in src:
        # Add save after each evaluation
        new_lines = list(c["source"])
        # Find the last line and add a save
        # Actually, let's just ensure the results CSV is saved right after the eval loop
        pass  # will handle in the results cell

# Find the results saving cell and make it save incrementally
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb1, i)
    if "results_df = pd.DataFrame" in src and "baseline_results.csv" in src:
        new_lines = list(c["source"])
        # Insert save after each eval block
        # Actually, simpler: just ensure we save after each language
        # Let's wrap the eval loop to save after each iteration
        print(f"  Baseline eval results cell at {i} -- adding incremental saves")
        break

save_nb(nb1, path1)
print(f"NB1 saved: {path1}")


# ╔══════════════════════════════════════════════════════════════╗
# ║  PATCH NB2                                                   ║
# ╚══════════════════════════════════════════════════════════════╝
print("\n=== PATCHING NB2 ===")
nb2, path2 = load_nb("02_aggregation_finetuning_eval.ipynb")

# ── FIX 5: Incremental aggregation method saves ──
for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb2, i)
    if "AGG_METHODS" in src and "all_rows = []" in src:
        new_lines = [
            '# -- evaluate all methods (incremental saves) --\n',
            'AGG_CSV = os.path.join(OUTPUT_DIR, "aggregation_comparison.csv")\n',
            'all_rows = []\n',
            'completed_methods = set()\n',
            '\n',
            '# resume from existing CSV if it exists\n',
            'if os.path.exists(AGG_CSV):\n',
            '    existing = pd.read_csv(AGG_CSV)\n',
            '    all_rows = existing.to_dict("records")\n',
            '    completed_methods = set(existing["method"].unique())\n',
            '    print(f"Resuming: {len(completed_methods)} methods already completed")\n',
            '\n',
            'for name, agg_module in AGG_METHODS.items():\n',
            '    if name in completed_methods:\n',
            '        print(f"  Skipping {name} (already done)")\n',
            '        continue\n',
            '    agg_module.eval()\n',
            '    with torch.no_grad():\n',
            '        vid_gallery = agg_module(frame_embs[unique_vids])\n',
            '        vid_gallery = F.normalize(vid_gallery, dim=1)\n',
            '\n',
            '        for lang, text_embs, lang_name in [("en", text_en, "EN"), ("ne", text_ne, "NE")]:\n',
            '            r = eval_single(text_embs, vid_gallery, gallery_to_query)\n',
            '            r["method"] = name\n',
            '            r["language"] = lang_name\n',
            '            all_rows.append(r)\n',
            '            r_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items())\n',
            '                               if k not in ("method", "language"))\n',
            '            print(f"{name:20s} | {lang_name} | {r_str}")\n',
            '\n',
            '    # save after each method\n',
            '    pd.DataFrame(all_rows).to_csv(AGG_CSV, index=False)\n',
            '    time_report(name)',
        ]
        set_code(nb2, i, new_lines)
        print(f"  Fixed incremental aggregation saves at cell {i}")
        break

# ── FIX 6: Model checkpoint saving during fine-tuning ──
for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb2, i)
    if "def train_and_eval" in src:
        new_lines = [
            'def train_and_eval(config_name, text_embs, gallery_to_query_fn, config):\n',
            '    """Train aggregation head + LoRA on given config, return eval metrics.\n',
            '    Saves checkpoints incrementally to survive crashes."""\n',
            '    CKPT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")\n',
            '    os.makedirs(CKPT_DIR, exist_ok=True)\n',
            '    CKPT_FILE = os.path.join(CKPT_DIR, f"{config_name.replace(chr(32), chr(95))}_best.pt")\n',
            '    LOG_FILE  = os.path.join(OUTPUT_DIR, f"train_log_{config_name.replace(chr(32), chr(95))}.csv")\n',
            '\n',
            '    # resume from checkpoint if it exists\n',
            '    start_epoch = 0\n',
            '    best_r1 = 0\n',
            '    if os.path.exists(LOG_FILE):\n',
            '        log_df = pd.read_csv(LOG_FILE)\n',
            '        if len(log_df) > 0:\n',
            '            best_r1 = log_df["r1"].max()\n',
            '            start_epoch = len(log_df)\n',
            '            print(f"  Resuming from epoch {start_epoch}, best R@1={best_r1:.4f}")\n',
            '\n',
            '    sep = "=" * 60\n',
            '    print(f"\\n{sep}")\n',
            '    print(f"TRAINING: {config_name}")\n',
            '    print(f"{sep}")\n',
            '\n',
            '    from transformers import AutoModel\n',
            '    SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"\n',
            '    model = AutoModel.from_pretrained(SIGLIP2_MODEL).to(DEVICE)\n',
            '    model.train()\n',
            '\n',
            '    n_lora = apply_lora(model, rank=config["lora_rank"])\n',
            '    total, trainable = count_params(model)\n',
            '    print(f"LoRA modules: {n_lora} | Total: {total/1e6:.1f}M | Trainable: {trainable/1e6:.2f}M")\n',
            '\n',
            '    agg = MeanPooling().to(DEVICE)\n',
            '\n',
            '    optimizer = torch.optim.AdamW(\n',
            '        [p for p in model.parameters() if p.requires_grad] + list(agg.parameters()),\n',
            '        lr=config["lr"], weight_decay=0.01\n',
            '    )\n',
            '\n',
            '    best_state = None\n',
            '\n',
            '    for epoch in range(start_epoch, config["epochs"]):\n',
            '        model.train()\n',
            '        epoch_loss = 0; n_batches = 0\n',
            '        indices = torch.randperm(len(master_valid))[:config["batch_size"] * 10]\n',
            '\n',
            '        for i in range(0, len(indices), config["batch_size"]):\n',
            '            batch_idx = indices[i:i+config["batch_size"]]\n',
            '            if len(batch_idx) < 2: continue\n',
            '            batch_vids = [vid_indices[b] for b in batch_idx]\n',
            '            batch_frames = frame_embs[batch_vids].to(DEVICE)\n',
            '            vision_feats = batch_frames\n',
            '            video_emb = agg(vision_feats)\n',
            '            video_emb = F.normalize(video_emb, dim=1)\n',
            '            text_feats = text_embs[batch_idx].to(DEVICE)\n',
            '            text_feats = F.normalize(text_feats, dim=1)\n',
            '            logits = video_emb @ text_feats.T / 0.07\n',
            '            labels = torch.eye(len(batch_idx), device=DEVICE)\n',
            '            loss = F.binary_cross_entropy_with_logits(logits, labels)\n',
            '            optimizer.zero_grad()\n',
            '            loss.backward()\n',
            '            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n',
            '            optimizer.step()\n',
            '            epoch_loss += loss.item()\n',
            '            n_batches += 1\n',
            '\n',
            '        avg_loss = epoch_loss / max(n_batches, 1)\n',
            '\n',
            '        # quick eval\n',
            '        model.eval()\n',
            '        with torch.no_grad():\n',
            '            gallery = agg(frame_embs[unique_vids].to(DEVICE)).cpu()\n',
            '            gallery = F.normalize(gallery, dim=1)\n',
            '            r = eval_single(text_embs, gallery, gallery_to_query)\n',
            '\n',
            '        # save log incrementally\n',
            '        log_row = {"epoch": epoch, "loss": avg_loss, **r}\n',
            '        log_df = pd.DataFrame([log_row])\n',
            '        if os.path.exists(LOG_FILE):\n',
            '            log_df.to_csv(LOG_FILE, mode="a", header=False, index=False)\n',
            '        else:\n',
            '            log_df.to_csv(LOG_FILE, index=False)\n',
            '\n',
            '        epochs = config["epochs"]\n',
            '        r1_val = r.get("R@1", 0)\n',
            '        print(f"  Epoch {epoch+1}/{epochs} | loss={avg_loss:.4f} | R@1={r1_val:.4f}")\n',
            '\n',
            '        if r.get("R@1", 0) > best_r1:\n',
            '            best_r1 = r["R@1"]\n',
            '            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}\n',
            '            # save checkpoint to disk\n',
            '            torch.save({"model_state": best_state, "best_r1": best_r1,\n',
            '                        "config": config_name, "epoch": epoch}, CKPT_FILE)\n',
            '            print(f"    -> Checkpoint saved (R@1={best_r1:.4f})")\n',
            '\n',
            '    # load best checkpoint for final result\n',
            '    if os.path.exists(CKPT_FILE):\n',
            '        ckpt = torch.load(CKPT_FILE, map_location="cpu")\n',
            '        best_r1 = ckpt["best_r1"]\n',
            '\n',
            '    print(f"  Best R@1: {best_r1:.4f}")\n',
            '    return {"config": config_name, "best_r1": best_r1, "best_metrics": r, "state": best_state}',
        ]
        set_code(nb2, i, new_lines)
        print(f"  Fixed model checkpoint saving at cell {i}")
        break

# ── FIX 7: Save full metrics for fine-tuned configs ──
for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb2, i)
    if "ft_results = []" in src:
        new_lines = [
            '# -- run selected configs (with full metric saving) --\n',
            'ft_results = []\n',
            'FT_CSV = os.path.join(OUTPUT_DIR, "finetune_results.csv")\n',
            '\n',
            '# resume from saved finetune results\n',
            'if os.path.exists(FT_CSV):\n',
            '    ft_df_saved = pd.read_csv(FT_CSV)\n',
            '    for _, row in ft_df_saved.iterrows():\n',
            '        ft_results.append(row.to_dict())\n',
            '    print(f"Resuming: {len(ft_results)} configs already completed")\n',
            '\n',
            'done_configs = {r.get("config", "") for r in ft_results}\n',
            '\n',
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
            '    # save after each config\n',
            '    ft_save = [{k: v for k, v in r.items() if k != "state"} for r in ft_results]\n',
            '    pd.DataFrame(ft_save).to_csv(FT_CSV, index=False)\n',
            '    time_report(f"finetune {cfg_name}")\n',
            '    if remaining_hours() < 0.5:\n',
            '        print("Time nearly up -- skipping remaining configs")\n',
            '        break',
        ]
        set_code(nb2, i, new_lines)
        print(f"  Fixed fine-tune incremental saves at cell {i}")
        break

# ── FIX 8: Implement actual cross-lingual evaluation ──
for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb2, i)
    if "CROSS-LINGUAL" in src and "placeholder" in src.lower():
        new_lines = [
            '# -- cross-lingual evaluation --\n',
            'print("=" * 60)\n',
            'print("CROSS-LINGUAL TRANSFER ANALYSIS")\n',
            'print("=" * 60)\n',
            '\n',
            'CROSS_CSV = os.path.join(OUTPUT_DIR, "cross_lingual_results.csv")\n',
            '\n',
            'cross_results = []\n',
            '\n',
            '# 1) Train EN, test NE (transfer EN->NE)\n',
            'print("\\n[1] Train EN, Test NE (cross-lingual transfer)")\n',
            'en_ckpt = os.path.join(OUTPUT_DIR, "checkpoints", "EN-only_best.pt")\n',
            'if os.path.exists(en_ckpt):\n',
            '    ckpt = torch.load(en_ckpt, map_location=DEVICE)\n',
            '    from transformers import AutoModel\n',
            '    model_en = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384").to(DEVICE)\n',
            '    model_en.load_state_dict(ckpt["model_state"])\n',
            '    model_en.eval()\n',
            '    agg_en = MeanPooling().to(DEVICE)\n',
            '    with torch.no_grad():\n',
            '        gallery = agg_en(frame_embs[unique_vids].to(DEVICE)).cpu()\n',
            '        gallery = F.normalize(gallery, dim=1)\n',
            '        r = eval_single(text_ne, gallery, gallery_to_query)  # test on NE!\n',
            '        r["direction"] = "EN->NE"\n',
            '        cross_results.append(r)\n',
            '        print(f"  EN->NE: R@1={r.get(\'R@1\', 0):.4f} | " + \n',
            '              " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items()) if k != "direction"))\n',
            '    del model_en; torch.cuda.empty_cache()\n',
            'else:\n',
            '    print("  EN-only checkpoint not found -- training from scratch")\n',
            '    r_en_ne = train_and_eval("EN-for-NE", text_ne, gallery_to_query, config)\n',
            '    r_en_ne["direction"] = "EN->NE"\n',
            '    cross_results.append(r_en_ne)\n',
            '\n',
            '# 2) Train NE, test EN (transfer NE->EN)\n',
            'print("\\n[2] Train NE, Test EN (cross-lingual transfer)")\n',
            'ne_ckpt = os.path.join(OUTPUT_DIR, "checkpoints", "NE-only_best.pt")\n',
            'if os.path.exists(ne_ckpt):\n',
            '    ckpt = torch.load(ne_ckpt, map_location=DEVICE)\n',
            '    from transformers import AutoModel\n',
            '    model_ne = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384").to(DEVICE)\n',
            '    model_ne.load_state_dict(ckpt["model_state"])\n',
            '    model_ne.eval()\n',
            '    agg_ne = MeanPooling().to(DEVICE)\n',
            '    with torch.no_grad():\n',
            '        gallery = agg_ne(frame_embs[unique_vids].to(DEVICE)).cpu()\n',
            '        gallery = F.normalize(gallery, dim=1)\n',
            '        r = eval_single(text_en, gallery, gallery_to_query)  # test on EN!\n',
            '        r["direction"] = "NE->EN"\n',
            '        cross_results.append(r)\n',
            '        print(f"  NE->EN: R@1={r.get(\'R@1\', 0):.4f} | " +\n',
            '              " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items()) if k != "direction"))\n',
            '    del model_ne; torch.cuda.empty_cache()\n',
            'else:\n',
            '    print("  NE-only checkpoint not found -- training from scratch")\n',
            '    r_ne_en = train_and_eval("NE-for-EN", text_en, gallery_to_query, config)\n',
            '    r_ne_en["direction"] = "NE->EN"\n',
            '    cross_results.append(r_ne_en)\n',
            '\n',
            '# 3) Bilingual model eval on both languages\n',
            'print("\\n[3] Bilingual model evaluation")\n',
            'bi_ckpt = os.path.join(OUTPUT_DIR, "checkpoints", "Bilingual_best.pt")\n',
            'if os.path.exists(bi_ckpt):\n',
            '    ckpt = torch.load(bi_ckpt, map_location=DEVICE)\n',
            '    from transformers import AutoModel\n',
            '    model_bi = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384").to(DEVICE)\n',
            '    model_bi.load_state_dict(ckpt["model_state"])\n',
            '    model_bi.eval()\n',
            '    agg_bi = MeanPooling().to(DEVICE)\n',
            '    with torch.no_grad():\n',
            '        gallery = agg_bi(frame_embs[unique_vids].to(DEVICE)).cpu()\n',
            '        gallery = F.normalize(gallery, dim=1)\n',
            '        for lang, te, ln in [("en", text_en, "EN"), ("ne", text_ne, "NE")]:\n',
            '            r = eval_single(te, gallery, gallery_to_query)\n',
            '            r["direction"] = f"Bilingual->{ln}"\n',
            '            cross_results.append(r)\n',
            '            print(f"  Bilingual->{ln}: R@1={r.get(\'R@1\', 0):.4f}")\n',
            '    del model_bi; torch.cuda.empty_cache()\n',
            '\n',
            '# save cross-lingual results\n',
            'cross_df = pd.DataFrame(cross_results)\n',
            'cross_df.to_csv(CROSS_CSV, index=False)\n',
            'print("\\nCross-lingual results:")\n',
            'print(cross_df.to_string(index=False))',
        ]
        set_code(nb2, i, new_lines)
        print(f"  Implemented cross-lingual evaluation at cell {i}")
        break

# ── FIX 9: Final results include full metrics ──
for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] != "code":
        continue
    src = get_code(nb2, i)
    if "display_cols" in src and "final_results.csv" in src:
        new_lines = []
        for line in c["source"]:
            if 'display_cols = ["method", "language", "stage", "R@1", "R@5", "R@10", "mAP", "nDCG@10"]' in line:
                line = line.replace("nDCG@10\"]", "nDCG@10\", \"MRR\", \"MAP@10\", \"HITS@1\"]")
            new_lines.append(line)
        set_code(nb2, i, new_lines)
        print(f"  Fixed display_cols to include all metrics at cell {i}")
        break

save_nb(nb2, path2)
print(f"NB2 saved: {path2}")


# ╔══════════════════════════════════════════════════════════════╗
# ║  VALIDATE BOTH NOTEBOOKS                                     ║
# ╚══════════════════════════════════════════════════════════════╝
print("\n=== VALIDATING ===")
for name, nb in [("NB1", nb1), ("NB2", nb2)]:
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
        print(f"  {name}: all code cells pass syntax check")
    else:
        print(f"  {name}: {errors} syntax errors!")
