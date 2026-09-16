# -*- coding: utf-8 -*-
"""Fix NB2 OOM: batch GPU transfers, add memory cleanup."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

nb2_path = "D:/t2v_v2t/analysis/02_aggregation_finetuning_eval.ipynb"
with open(nb2_path, "r", encoding="utf-8") as f:
    nb2 = json.load(f)

# ── FIX cell 16: train_and_eval — batch GPU transfers, cleanup after ──
cell16_lines = [
    'def train_and_eval(config_name, text_embs, gallery_to_query_fn, config):\n',
    '    """Train aggregation head + LoRA on given config, return eval metrics.\n',
    '    Saves checkpoints incrementally to survive crashes.\n',
    '    Memory-efficient: batch GPU transfers, cleanup after each call."""\n',
    '    import gc\n',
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
    '    # free GPU memory before loading model\n',
    '    gc.collect()\n',
    '    torch.cuda.empty_cache()\n',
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
    '    best_r = None\n',
    '    EVAL_BATCH = 128  # process eval embeddings in batches to avoid OOM\n',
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
    '            # free batch memory\n',
    '            del batch_frames, vision_feats, video_emb, text_feats, logits, labels, loss\n',
    '            torch.cuda.empty_cache()\n',
    '\n',
    '        avg_loss = epoch_loss / max(n_batches, 1)\n',
    '\n',
    '        # quick eval (batched GPU transfer to avoid OOM)\n',
    '        model.eval()\n',
    '        with torch.no_grad():\n',
    '            vid_idx_list = list(unique_vids)\n',
    '            all_gallery = []\n',
    '            for bi in range(0, len(vid_idx_list), EVAL_BATCH):\n',
    '                batch_vid = vid_idx_list[bi:bi+EVAL_BATCH]\n',
    '                g = agg(frame_embs[batch_vid].to(DEVICE)).cpu()\n',
    '                all_gallery.append(F.normalize(g, dim=1))\n',
    '            gallery = torch.cat(all_gallery, dim=0)\n',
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
    '            best_r = r.copy()\n',
    '            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}\n',
    '            torch.save({"model_state": best_state, "best_r1": best_r1,\n',
    '                        "config": config_name, "epoch": epoch}, CKPT_FILE)\n',
    '            print(f"    -> Checkpoint saved (R@1={best_r1:.4f})")\n',
    '\n',
    '    # cleanup GPU memory\n',
    '    del model, agg, optimizer\n',
    '    gc.collect()\n',
    '    torch.cuda.empty_cache()\n',
    '\n',
    '    if os.path.exists(CKPT_FILE):\n',
    '        ckpt = torch.load(CKPT_FILE, map_location="cpu")\n',
    '        best_r1 = ckpt["best_r1"]\n',
    '\n',
    '    print(f"  Best R@1: {best_r1:.4f}")\n',
    '    return {"config": config_name, "best_r1": best_r1, "best_metrics": best_r or r, "state": best_state}',
]

nb2["cells"][16]["source"] = cell16_lines
print("Fixed cell 16: train_and_eval with batched eval and memory cleanup")

# ── FIX cell 20: cross-lingual — add cleanup between model loads ──
c20 = nb2["cells"][20]
src20_lines = c20["source"] if isinstance(c20["source"], list) else [c20["source"]]
new_c20 = []
for line in src20_lines:
    new_c20.append(line)
# Add gc import and cleanup after each model load
# Actually, let's rewrite cell 20 entirely for safety
cell20_lines = [
    '# -- cross-lingual evaluation (memory-efficient) --\n',
    'import gc\n',
    'print("=" * 60)\n',
    'print("CROSS-LINGUAL TRANSFER ANALYSIS")\n',
    'print("=" * 60)\n',
    '\n',
    'CROSS_CSV = os.path.join(OUTPUT_DIR, "cross_lingual_results.csv")\n',
    '\n',
    'cross_results = []\n',
    'EVAL_BATCH = 128\n',
    '\n',
    'def _eval_cross(model, agg, text_embs, direction):\n',
    '    """Evaluate a loaded model cross-lingually, batched to avoid OOM."""\n',
    '    model.eval()\n',
    '    with torch.no_grad():\n',
    '        vid_idx_list = list(unique_vids)\n',
    '        all_gallery = []\n',
    '        for bi in range(0, len(vid_idx_list), EVAL_BATCH):\n',
    '            batch_vid = vid_idx_list[bi:bi+EVAL_BATCH]\n',
    '            g = agg(frame_embs[batch_vid].to(DEVICE)).cpu()\n',
    '            all_gallery.append(F.normalize(g, dim=1))\n',
    '        gallery = torch.cat(all_gallery, dim=0)\n',
    '        r = eval_single(text_embs, gallery, gallery_to_query)\n',
    '        r["direction"] = direction\n',
    '        r1 = r.get("R@1", 0)\n',
    '        rstr = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items()) if k != "direction")\n',
    '        print(f"  {direction}: R@1={r1:.4f} | {rstr}")\n',
    '        return r\n',
    '\n',
    '# 1) Train EN, test NE (transfer EN->NE)\n',
    'print("\\n[1] Train EN, Test NE (cross-lingual transfer)")\n',
    'en_ckpt = os.path.join(OUTPUT_DIR, "checkpoints", "EN-only_best.pt")\n',
    'if os.path.exists(en_ckpt):\n',
    '    gc.collect(); torch.cuda.empty_cache()\n',
    '    ckpt = torch.load(en_ckpt, map_location="cpu")  # load to CPU first\n',
    '    from transformers import AutoModel\n',
    '    model_en = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384").to(DEVICE)\n',
    '    model_en.load_state_dict(ckpt["model_state"])\n',
    '    agg_en = MeanPooling().to(DEVICE)\n',
    '    r = _eval_cross(model_en, agg_en, text_ne, "EN->NE")\n',
    '    cross_results.append(r)\n',
    '    del model_en, agg_en, ckpt\n',
    '    gc.collect(); torch.cuda.empty_cache()\n',
    'else:\n',
    '    print("  EN-only checkpoint not found -- will train from scratch")\n',
    '    r_en_ne = train_and_eval("EN-for-NE", text_ne, gallery_to_query, config)\n',
    '    r_en_ne["direction"] = "EN->NE"\n',
    '    cross_results.append(r_en_ne)\n',
    '\n',
    '# 2) Train NE, test EN (transfer NE->EN)\n',
    'print("\\n[2] Train NE, Test EN (cross-lingual transfer)")\n',
    'ne_ckpt = os.path.join(OUTPUT_DIR, "checkpoints", "NE-only_best.pt")\n',
    'if os.path.exists(ne_ckpt):\n',
    '    gc.collect(); torch.cuda.empty_cache()\n',
    '    ckpt = torch.load(ne_ckpt, map_location="cpu")\n',
    '    from transformers import AutoModel\n',
    '    model_ne = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384").to(DEVICE)\n',
    '    model_ne.load_state_dict(ckpt["model_state"])\n',
    '    agg_ne = MeanPooling().to(DEVICE)\n',
    '    r = _eval_cross(model_ne, agg_ne, text_en, "NE->EN")\n',
    '    cross_results.append(r)\n',
    '    del model_ne, agg_ne, ckpt\n',
    '    gc.collect(); torch.cuda.empty_cache()\n',
    'else:\n',
    '    print("  NE-only checkpoint not found -- will train from scratch")\n',
    '    r_ne_en = train_and_eval("NE-for-EN", text_en, gallery_to_query, config)\n',
    '    r_ne_en["direction"] = "NE->EN"\n',
    '    cross_results.append(r_ne_en)\n',
    '\n',
    '# 3) Bilingual model eval on both languages\n',
    'print("\\n[3] Bilingual model evaluation")\n',
    'bi_ckpt = os.path.join(OUTPUT_DIR, "checkpoints", "Bilingual_best.pt")\n',
    'if os.path.exists(bi_ckpt):\n',
    '    gc.collect(); torch.cuda.empty_cache()\n',
    '    ckpt = torch.load(bi_ckpt, map_location="cpu")\n',
    '    from transformers import AutoModel\n',
    '    model_bi = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384").to(DEVICE)\n',
    '    model_bi.load_state_dict(ckpt["model_state"])\n',
    '    agg_bi = MeanPooling().to(DEVICE)\n',
    '    for lang, te, ln in [("en", text_en, "EN"), ("ne", text_ne, "NE")]:\n',
    '        r = _eval_cross(model_bi, agg_bi, te, f"Bilingual->{ln}")\n',
    '        cross_results.append(r)\n',
    '    del model_bi, agg_bi, ckpt\n',
    '    gc.collect(); torch.cuda.empty_cache()\n',
    '\n',
    '# save cross-lingual results\n',
    'cross_df = pd.DataFrame(cross_results)\n',
    'cross_df.to_csv(CROSS_CSV, index=False)\n',
    'print("\\nCross-lingual results:")\n',
    'print(cross_df.to_string(index=False))',
]

nb2["cells"][20]["source"] = cell20_lines
print("Fixed cell 20: cross-lingual with batched eval and memory cleanup")

# ── Also add gc import to cell 0 imports ──
cell0 = nb2["cells"][0]
src0 = "".join(cell0["source"]) if isinstance(cell0["source"], list) else cell0["source"]
if "import gc" not in src0:
    new_src0 = cell0["source"] if isinstance(cell0["source"], list) else cell0["source"].split("\n")
    # Insert "import gc" after "import random"
    new_lines = []
    for line in new_src0:
        new_lines.append(line)
        if "import random" in line:
            new_lines.append("import gc\n")
    nb2["cells"][0]["source"] = new_lines
    print("Added 'import gc' to cell 0")

with open(nb2_path, "w", encoding="utf-8") as f:
    json.dump(nb2, f, indent=1, ensure_ascii=False)

# Validate
print("\n=== VALIDATING ===")
with open(nb2_path, "r", encoding="utf-8") as f:
    nb2 = json.load(f)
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
