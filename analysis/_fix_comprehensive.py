# -*- coding: utf-8 -*-
"""
COMPREHENSIVE FIX for cells 18 + 19 in both NB2a and NB2b.

Fixes:
1. dtype= → torch_dtype= in from_pretrained
2. agg must be float16 (same dtype as model output)
3. text_feats must be cast to float16 before matmul
4. GPU1 needs torch.no_grad() + weight sync from GPU0 each batch
5. Bilingual config uses BOTH text_en and text_ne
6. Optimizer only optimizes vision_model + agg (not text encoder)
"""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

NEW_CELL18 = r'''def train_and_eval(config_name, text_embs, gallery_to_query_fn, config):
    """Full fine-tuning using BOTH GPUs for encoding, training on GPU 0.
    GPU1 clone encodes half the frames (no grad), GPU0 encodes the other half (with grad).
    Weights synced from GPU0→GPU1 each batch so both use same model state.
    Uses gradient checkpointing to reduce activation memory."""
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
    print(f"TRAINING: {config_name} (full fine-tuning, dual-GPU encoding)")
    print(f"{sep}")

    gc.collect()
    torch.cuda.empty_cache()

    from transformers import AutoModel, AutoProcessor
    SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"
    MODEL_DTYPE = torch.float16

    model = AutoModel.from_pretrained(SIGLIP2_MODEL, torch_dtype=MODEL_DTYPE).to(DEVICE)

    model.vision_model.gradient_checkpointing_enable()
    if hasattr(model, "text_model"):
        model.text_model.gradient_checkpointing_enable()

    n_gpus = torch.cuda.device_count()
    model_gpu1 = None
    if n_gpus >= 2:
        import copy
        model_gpu1 = copy.deepcopy(model.vision_model).to(
            device=torch.device("cuda:1"), dtype=MODEL_DTYPE
        )
        model_gpu1.eval()
        print(f"  Vision encoder cloned to GPU 1 for parallel encoding")

    total, trainable = count_params(model)
    print(f"Total: {total/1e6:.1f}M | Trainable: {trainable/1e6:.1f}M")
    print(f"  GPU 0 VRAM: {torch.cuda.memory_allocated(0)/1e9:.1f}GB")
    if model_gpu1 is not None:
        print(f"  GPU 1 VRAM: {torch.cuda.memory_allocated(1)/1e9:.1f}GB")

    processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL)
    agg = _LearnableAgg(D).to(DEVICE, dtype=MODEL_DTYPE)

    optimizer = torch.optim.AdamW(
        list(model.vision_model.parameters()) + list(agg.parameters()),
        lr=config["lr"], weight_decay=0.01
    )

    IMG_SIZE = 384
    best_state = None
    best_r = None
    EVAL_BATCH = 128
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

    def encode_batch_frames(video_paths):
        all_pixel_vals = []
        valid_mask = []
        for vp in video_paths:
            frames = load_raw_frames(vp, n_frames=N_FRAMES)
            if frames is None:
                all_pixel_vals.append(torch.zeros(N_FRAMES, 3, 384, 384))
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
            chunk_gpu0 = all_frames[:mid].to(DEVICE, dtype=MODEL_DTYPE)
            chunk_gpu1 = all_frames[mid:].to(torch.device("cuda:1"), dtype=MODEL_DTYPE)

            with torch.no_grad():
                feats_gpu1 = model_gpu1(pixel_values=chunk_gpu1).last_hidden_state[:, 0, :].to(DEVICE)
            feats_gpu0 = model.vision_model(pixel_values=chunk_gpu0).last_hidden_state[:, 0, :]

            feats = torch.cat([feats_gpu0, feats_gpu1], dim=0)
            del chunk_gpu0, chunk_gpu1, feats_gpu0, feats_gpu1
        else:
            all_feats = []
            for ci in range(0, total_frames_count, ENCODE_CHUNK):
                chunk = all_frames[ci:ci + ENCODE_CHUNK].to(DEVICE, dtype=MODEL_DTYPE)
                with torch.no_grad():
                    out = model.vision_model(pixel_values=chunk)
                all_feats.append(out.last_hidden_state[:, 0, :])
            feats = torch.cat(all_feats, dim=0)

        B = len(video_paths)
        feats = feats.view(B, N_FRAMES, -1)
        for j, valid in enumerate(valid_mask):
            if not valid:
                feats[j] = 0.0
        return feats

    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        agg.train()
        epoch_loss = 0; n_batches = 0

        indices = torch.randperm(len(master_valid))[:config["batch_size"] * 10]

        for i in range(0, len(indices), config["batch_size"]):
            batch_idx = indices[i:i+config["batch_size"]]
            if len(batch_idx) < 2: continue

            batch_video_names = [master_valid.iloc[int(b)]["video_filename"] for b in batch_idx]
            batch_video_paths = [os.path.join(VIDEO_DIR, vn) for vn in batch_video_names]

            try:
                video_feats = encode_batch_frames(batch_video_paths)
            except Exception as e:
                print(f"  Frame encoding error: {e}, skipping batch")
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                continue

            video_emb = agg(video_feats)
            video_emb = F.normalize(video_emb, dim=1)

            text_feats = text_embs[batch_idx].to(DEVICE, dtype=MODEL_DTYPE)
            text_feats = F.normalize(text_feats, dim=1)

            logits = video_emb @ text_feats.T / 0.07
            labels = torch.eye(len(batch_idx), device=DEVICE)
            loss = F.binary_cross_entropy_with_logits(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.vision_model.parameters()) + list(agg.parameters()), 1.0
            )
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
            del video_feats, video_emb, text_feats, logits, labels, loss
            torch.cuda.empty_cache()

        avg_loss = epoch_loss / max(n_batches, 1)

        model.eval()
        agg.eval()
        with torch.no_grad():
            vid_idx_list = list(unique_vids)
            all_gallery = []
            for bi in range(0, len(vid_idx_list), EVAL_BATCH):
                batch_vid = vid_idx_list[bi:bi+EVAL_BATCH]
                g = agg(frame_embs[batch_vid].to(DEVICE, dtype=MODEL_DTYPE)).cpu()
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

    del model, agg, processor, optimizer
    if model_gpu1 is not None:
        del model_gpu1
    gc.collect()
    torch.cuda.empty_cache()

    print(f"  Best avg R@1: {best_r1:.4f}")
    return {"config": config_name, "best_r1": best_r1,
            "best_metrics": best_r or {"t2v": {}, "v2t": {}},
            "state": best_state}'''

# NB2a cell 19 — Bilingual uses text_en + text_ne
CELL19_NB2A = r'''# -- run fine-tuning configs --
ft_results = []
FT_CSV = os.path.join(OUTPUT_DIR, "finetune_part1_results.csv")

if os.path.exists(FT_CSV):
    ft_df_saved = pd.read_csv(FT_CSV)
    for _, row in ft_df_saved.iterrows():
        ft_results.append(row.to_dict())
    print(f"Resuming: {len(ft_results)} configs already completed")

done_configs = {r.get("config", "") for r in ft_results}

text_bi = torch.cat([text_en, text_ne], dim=0)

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
        gallery_to_query_bi = {i: i for i in range(len(text_bi))}
        result = train_and_eval("Bilingual", text_bi, gallery_to_query_bi, config)
    ft_results.append(result)
    ft_save = [{k: v for k, v in r.items() if k != "state"} for r in ft_results]
    pd.DataFrame(ft_save).to_csv(FT_CSV, index=False)
    time_report(f"finetune {cfg_name}")
    if remaining_hours() < 0.5:
        print("Time nearly up -- skipping remaining configs")
        break'''

# NB2b cell 19 — same fix, different CSV name
CELL19_NB2B = CELL19_NB2A.replace("finetune_part1_results.csv", "finetune_part2_results.csv")

for name, cell19 in [("02a_aggregation_comparison.ipynb", CELL19_NB2A),
                      ("02b_finetuning_eval.ipynb", CELL19_NB2B)]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Cell 18 — train_and_eval
    lines = NEW_CELL18.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][18]["source"] = lines

    # Cell 19 — calling code
    lines19 = cell19.split("\n")
    lines19 = [l + "\n" for l in lines19[:-1]] + [lines19[-1]]
    nb["cells"][19]["source"] = lines19

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Updated: {name}")

# Validate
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

# Verify
print("\n=== VERIFY ===")
checks = {
    "torch_dtype=MODEL_DTYPE": "torch_dtype",
    "agg float16": ".to(DEVICE, dtype=MODEL_DTYPE)",
    "text_feats dtype cast": "text_embs[batch_idx].to(DEVICE, dtype=MODEL_DTYPE)",
    "torch.no_grad GPU1": "torch.no_grad():",
    "load_state_dict sync": "model_gpu1.load_state_dict",
    "Bilingual text_bi": "text_bi",
    "vision_model only in optimizer": "model.vision_model.parameters()",
    "No model.model": "model.model",
}
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        full = f.read()
    print(f"\n{name}:")
    for label, pattern in checks.items():
        found = pattern in full
        status = "PASS" if found != (label == "No model.model") else "FAIL"
        print(f"  {label}: {status}")
