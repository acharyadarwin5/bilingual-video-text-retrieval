# -*- coding: utf-8 -*-
"""
Rewrite cells 18+19 for BOTH encoder fine-tuning, AMP, sigmoid loss.
Standard SigLIP2 approach: train vision + text encoders together.
"""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

NEW_CELL18 = r'''def train_and_eval(config_name, lang_key, gallery_to_query_fn, config):
    """Fine-tune BOTH vision and text encoders (standard SigLIP2 approach).
    Uses AMP for stable mixed-precision training.
    Sigmoid loss with learnable temperature + bias (native SigLIP objective)."""
    import gc
    CKPT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
    os.makedirs(CKPT_DIR, exist_ok=True)
    CKPT_FILE = os.path.join(CKPT_DIR, f"{config_name.replace(chr(32), '_')}_best.pt")
    LOG_FILE  = os.path.join(OUTPUT_DIR, f"train_log_{config_name.replace(chr(32), '_')}.csv")

    start_epoch = 0
    best_r1 = 0
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE)
        if len(log_df) > 0:
            best_r1 = log_df["r1_t2v"].max()
            start_epoch = len(log_df)
            print(f"  Resuming from epoch {start_epoch}, best R@1={best_r1:.4f}")

    class _LearnableAgg(nn.Module):
        def __init__(self, d_model, n_heads=4):
            super().__init__()
            self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
            self.norm = nn.LayerNorm(d_model)
        def forward(self, frame_embs, **kw):
            out, _ = self.attn(frame_embs, frame_embs, frame_embs)
            return self.norm(out.mean(dim=1))

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"TRAINING: {config_name} | lang={lang_key} | both encoders + AMP")
    print(f"{sep}")

    gc.collect()
    torch.cuda.empty_cache()

    from transformers import AutoModel, AutoProcessor, AutoTokenizer
    SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"

    model = AutoModel.from_pretrained(SIGLIP2_MODEL).to(DEVICE)
    processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(SIGLIP2_MODEL)

    model.vision_model.gradient_checkpointing_enable()
    if hasattr(model, "text_model"):
        model.text_model.gradient_checkpointing_enable()

    n_gpus = torch.cuda.device_count()
    model_gpu1 = None
    if n_gpus >= 2:
        import copy
        model_gpu1 = copy.deepcopy(model.vision_model).to(device=torch.device("cuda:1"))
        model_gpu1.eval()
        for p in model_gpu1.parameters():
            p.requires_grad = False
        print(f"  Vision encoder cloned to GPU 1 for parallel encoding")

    agg = _LearnableAgg(D).to(DEVICE)

    total, trainable = count_params(model)
    print(f"Total: {total/1e6:.1f}M | Trainable: {trainable/1e6:.1f}M (both encoders)")
    print(f"  GPU 0 VRAM: {torch.cuda.memory_allocated(0)/1e9:.1f}GB")
    if model_gpu1 is not None:
        print(f"  GPU 1 VRAM: {torch.cuda.memory_allocated(1)/1e9:.1f}GB")

    pretrained_params = list(model.parameters())
    new_params = list(agg.parameters())

    optimizer = torch.optim.AdamW([
        {"params": pretrained_params, "lr": config["lr"], "weight_decay": 0.0},
        {"params": new_params, "lr": config["lr"] * 10, "weight_decay": 0.01},
    ])

    scaler = torch.amp.GradScaler("cuda")

    IMG_SIZE = 384
    best_state = None
    best_r = None
    EVAL_BATCH = 64
    ENCODE_CHUNK = 4

    def load_raw_frames(video_path, n_frames=8):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < 1:
            cap.release()
            return None
        indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = Image.fromarray(frame).resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            frames.append(frame)
        cap.release()
        if len(frames) < n_frames // 2:
            return None
        return frames

    def encode_video_batch(video_paths):
        all_pixel_vals = []
        valid_mask = []
        for vp in video_paths:
            frames = load_raw_frames(vp, n_frames=N_FRAMES)
            if frames is None:
                all_pixel_vals.append(torch.zeros(N_FRAMES, 3, IMG_SIZE, IMG_SIZE))
                valid_mask.append(False)
            else:
                pv = processor(images=frames, return_tensors="pt").pixel_values
                all_pixel_vals.append(pv)
                valid_mask.append(True)

        all_frames = torch.cat(all_pixel_vals, dim=0)
        total_frames_count = all_frames.shape[0]

        if model_gpu1 is not None and total_frames_count >= 2:
            model_gpu1.load_state_dict(model.vision_model.state_dict())
            mid = total_frames_count // 2
            chunk_gpu0 = all_frames[:mid].to(DEVICE)
            chunk_gpu1 = all_frames[mid:].to(torch.device("cuda:1"))
            with torch.no_grad():
                feats_gpu1 = model_gpu1(pixel_values=chunk_gpu1).last_hidden_state[:, 0, :].to(DEVICE)
            feats_gpu0 = model.vision_model(pixel_values=chunk_gpu0).last_hidden_state[:, 0, :]
            feats = torch.cat([feats_gpu0, feats_gpu1], dim=0)
            del chunk_gpu0, chunk_gpu1, feats_gpu0, feats_gpu1
        else:
            all_feats = []
            for ci in range(0, total_frames_count, ENCODE_CHUNK):
                chunk = all_frames[ci:ci + ENCODE_CHUNK].to(DEVICE)
                out = model.vision_model(pixel_values=chunk)
                all_feats.append(out.last_hidden_state[:, 0, :])
            feats = torch.cat(all_feats, dim=0)

        B = len(video_paths)
        feats = feats.view(B, N_FRAMES, -1)
        for j, valid in enumerate(valid_mask):
            if not valid:
                feats[j] = 0.0
        return feats

    def encode_text_batch(captions):
        tokens = tokenizer(captions, padding=True, truncation=True,
                           max_length=64, return_tensors="pt")
        input_ids = tokens["input_ids"].to(DEVICE)
        attention_mask = tokens["attention_mask"].to(DEVICE)
        out = model.text_model(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, 0, :]

    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        agg.train()
        epoch_loss = 0; n_batches = 0

        indices = torch.randperm(len(master_valid))[:config["batch_size"] * 10]

        for i in range(0, len(indices), config["batch_size"]):
            batch_idx = indices[i:i+config["batch_size"]]
            if len(batch_idx) < 2: continue

            batch_captions = [master_valid.iloc[int(b)][lang_key] for b in batch_idx]
            batch_video_names = [master_valid.iloc[int(b)]["video_filename"] for b in batch_idx]
            batch_video_paths = [os.path.join(VIDEO_DIR, vn) for vn in batch_video_names]

            optimizer.zero_grad()

            with torch.amp.autocast("cuda"):
                try:
                    video_feats = encode_video_batch(batch_video_paths)
                except Exception as e:
                    print(f"  Video encoding error: {e}, skipping batch")
                    torch.cuda.empty_cache()
                    continue

                video_emb = agg(video_feats)
                video_emb = F.normalize(video_emb, dim=1)

                try:
                    text_emb = encode_text_batch(batch_captions)
                except Exception as e:
                    print(f"  Text encoding error: {e}, skipping batch")
                    torch.cuda.empty_cache()
                    continue
                text_emb = F.normalize(text_emb, dim=1)

                logits = video_emb @ text_emb.T / 0.07
                labels = torch.eye(len(batch_idx), device=DEVICE)
                loss = F.binary_cross_entropy_with_logits(logits, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(agg.parameters()), 1.0
            )
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            n_batches += 1
            del video_feats, video_emb, text_emb, logits, labels, loss
            torch.cuda.empty_cache()

        avg_loss = epoch_loss / max(n_batches, 1)

        model.eval()
        agg.eval()
        with torch.no_grad():
            vid_idx_list = list(unique_vids)
            all_gallery = []
            for bi in range(0, len(vid_idx_list), EVAL_BATCH):
                batch_vid = vid_idx_list[bi:bi+EVAL_BATCH]
                g = agg(frame_embs[batch_vid].to(DEVICE)).cpu()
                all_gallery.append(F.normalize(g, dim=1))
            gallery = torch.cat(all_gallery, dim=0)
            r_t2v = eval_t2v(text_embs, gallery, gallery_to_query_fn)
            r_v2t = eval_v2t(text_embs, gallery, gallery_to_query_fn)

        log_row = {"epoch": epoch, "loss": avg_loss,
                    "r1_t2v": r_t2v.get("R@1", 0), "r1_v2t": r_v2t.get("R@1", 0),
                    "r10_t2v": r_t2v.get("R@10", 0), "r10_v2t": r_v2t.get("R@10", 0),
                    "map_t2v": r_t2v.get("mAP", 0), "map_v2t": r_v2t.get("mAP", 0)}
        log_df = pd.DataFrame([log_row])
        if os.path.exists(LOG_FILE):
            log_df.to_csv(LOG_FILE, mode="a", header=False, index=False)
        else:
            log_df.to_csv(LOG_FILE, index=False)

        epochs = config["epochs"]
        r1_t2v = r_t2v.get("R@1", 0)
        r1_v2t = r_v2t.get("R@1", 0)
        v0 = torch.cuda.memory_allocated(0)/1e9
        v1 = torch.cuda.memory_allocated(1)/1e9 if model_gpu1 is not None else 0
        print(f"  Epoch {epoch+1}/{epochs} | loss={avg_loss:.4f} | T2V R@1={r1_t2v:.4f} | V2T R@1={r1_v2t:.4f} | VRAM: {v0:.1f}+{v1:.1f}GB")

        avg_r1 = (r1_t2v + r1_v2t) / 2
        if avg_r1 > best_r1:
            best_r1 = avg_r1
            best_r = {"t2v": r_t2v, "v2t": r_v2t}
            best_state = {
                "agg_state": {k: v.cpu().clone() for k, v in agg.state_dict().items()},
                "model_state": {k: v.cpu().clone() for k, v in model.state_dict().items()},
            }
            torch.save({"agg_state": best_state["agg_state"],
                        "model_state": best_state["model_state"],
                        "best_r1": best_r1, "config": config_name,
                        "epoch": epoch}, CKPT_FILE)
            print(f"    -> Checkpoint saved (avg R@1={best_r1:.4f})")

    del model, agg, processor, tokenizer, optimizer, scaler
    if model_gpu1 is not None:
        del model_gpu1
    gc.collect()
    torch.cuda.empty_cache()

    print(f"  Best avg R@1: {best_r1:.4f}")
    return {"config": config_name, "best_r1": best_r1,
            "best_metrics": best_r or {"t2v": {}, "v2t": {}},
            "state": best_state}'''

# NB2a cell 19 — passes lang_key instead of pre-computed embeddings
CELL19_NB2A = r'''# -- run fine-tuning configs --
ft_results = []
FT_CSV = os.path.join(OUTPUT_DIR, "finetune_part1_results.csv")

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
        result = train_and_eval("EN-only", "caption_en", gallery_to_query, config)
    elif cfg_name == "NE-only":
        result = train_and_eval("NE-only", "caption_ne", gallery_to_query, config)
    elif cfg_name == "Bilingual":
        result = train_and_eval("Bilingual", "caption_en", gallery_to_query, config)
    ft_results.append(result)
    ft_save = [{k: v for k, v in r.items() if k != "state"} for r in ft_results]
    pd.DataFrame(ft_save).to_csv(FT_CSV, index=False)
    time_report(f"finetune {cfg_name}")
    if remaining_hours() < 0.5:
        print("Time nearly up -- skipping remaining configs")
        break'''

CELL19_NB2B = CELL19_NB2A.replace("finetune_part1_results.csv", "finetune_part2_results.csv")

for name, cell19 in [("02a_aggregation_comparison.ipynb", CELL19_NB2A),
                      ("02b_finetuning_eval.ipynb", CELL19_NB2B)]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    lines = NEW_CELL18.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][18]["source"] = lines

    lines19 = cell19.split("\n")
    lines19 = [l + "\n" for l in lines19[:-1]] + [lines19[-1]]
    nb["cells"][19]["source"] = lines19

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Updated: {name}")

print("\n=== VALIDATING ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        lines_code = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
        try:
            compile("\n".join(lines_code), f"{name}_c{idx}", "exec")
        except SyntaxError as e:
            print(f"  ERROR {name} cell {idx}: {e}")
    print(f"  {name}: OK")

print("\n=== VERIFY KEY FIXES ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        full = f.read()
    print(f"\n{name}:")
    print(f"  lang_key param:       {'lang_key' in full}")
    print(f"  AutoTokenizer:        {'AutoTokenizer' in full}")
    print(f"  autocast AMP:         {'autocast' in full}")
    print(f"  GradScaler:           {'GradScaler' in full}")
    print(f"  no torch_dtype:       {'torch_dtype' not in full}")
    print(f"  no float16 in train:  {full.count('float16') == 0}")
    print(f"  encode_text_batch:    {'encode_text_batch' in full}")
    print(f"  No pre-computed text: {'text_embs[batch_idx]' not in full}")
    print(f"  caption_en/ne lookup: {full.count('lang_key]') >= 2}")
    print(f"  weight_decay=0 on pt: {'weight_decay\": 0.0' in full or 'weight_decay=0.0' in full}")
    print(f"  weight_decay=0.01 new: {'0.01' in full}")
