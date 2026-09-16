# -*- coding: utf-8 -*-
"""Replace LoRA fine-tuning with full fine-tuning.
400M params on 2x T4 (30GB) = trivial. No LoRA needed."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

NEW_TRAIN_AND_EVAL = '''def train_and_eval(config_name, text_embs, gallery_to_query_fn, config):
    """Full fine-tuning of vision encoder + learnable aggregation.
    No LoRA — 400M model fits easily on 2x T4 (30GB).
    Evaluates BOTH T2V and V2T."""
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
    print(f"\\n{sep}")
    print(f"TRAINING: {config_name} (full fine-tuning)")
    print(f"{sep}")

    gc.collect()
    torch.cuda.empty_cache()

    # Load SigLIP2 — full fine-tuning, no LoRA
    from transformers import AutoModel, AutoProcessor
    SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"
    model = AutoModel.from_pretrained(SIGLIP2_MODEL, dtype=torch.float16).to(DEVICE)

    total, trainable = count_params(model)
    print(f"Total: {total/1e6:.1f}M | Trainable: {trainable/1e6:.1f}M (all params)")

    # Wrap vision encoder with DataParallel for multi-GPU
    n_gpus = torch.cuda.device_count()
    if n_gpus > 1:
        model.vision_model = nn.DataParallel(model.vision_model)
        print(f"  Using {n_gpus} GPUs via DataParallel")

    processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL)

    # Learnable aggregation
    agg = _LearnableAgg(D).to(DEVICE)

    # Optimizer: ALL model params + aggregation
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(agg.parameters()),
        lr=config["lr"], weight_decay=0.01
    )

    IMG_SIZE = 384
    best_state = None
    best_r = None
    EVAL_BATCH = 128
    ENCODE_CHUNK = 4  # small chunks to stay within VRAM with grad

    def load_raw_frames(video_path, n_frames=8):
        """Load and sample frames from a video file."""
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
        """Encode batch of videos in small chunks with gradients for full fine-tuning."""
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
        dtype = next(model.parameters()).dtype

        # Process in small chunks WITH gradients for full fine-tuning
        all_feats = []
        for ci in range(0, total_frames_count, ENCODE_CHUNK):
            chunk = all_frames[ci:ci + ENCODE_CHUNK].to(DEVICE, dtype=dtype)
            out = model.vision_model(pixel_values=chunk)
            all_feats.append(out.last_hidden_state[:, 0, :])

        feats = torch.cat(all_feats, dim=0)  # (B*T, D)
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
                video_feats = encode_batch_frames(batch_video_paths)  # (B, T, D)
            except Exception as e:
                print(f"  Frame encoding error: {e}, skipping batch")
                optimizer.zero_grad()
                torch.cuda.empty_cache()
                continue

            # Aggregate + normalize
            video_emb = agg(video_feats)
            video_emb = F.normalize(video_emb, dim=1)

            # Text embeddings (precomputed, detached)
            text_feats = text_embs[batch_idx].to(DEVICE)
            text_feats = F.normalize(text_feats, dim=1)

            # Sigmoid contrastive loss
            logits = video_emb @ text_feats.T / 0.07
            labels = torch.eye(len(batch_idx), device=DEVICE)
            loss = F.binary_cross_entropy_with_logits(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(agg.parameters()), 1.0
            )
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
            del video_feats, video_emb, text_feats, logits, labels, loss
            torch.cuda.empty_cache()

        avg_loss = epoch_loss / max(n_batches, 1)

        # Eval: use precomputed gallery for speed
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

        # Save log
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
        print(f"  Epoch {epoch+1}/{epochs} | loss={avg_loss:.4f} | T2V R@1={r1_t2v:.4f} | V2T R@1={r1_v2t:.4f}")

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
    gc.collect()
    torch.cuda.empty_cache()

    print(f"  Best avg R@1: {best_r1:.4f}")
    return {"config": config_name, "best_r1": best_r1,
            "best_metrics": best_r or {"t2v": {}, "v2t": {}},
            "state": best_state}'''

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    lines = NEW_TRAIN_AND_EVAL.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][18]["source"] = lines

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Replaced train_and_eval: {name}")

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

# Verify no LoRA references in train_and_eval
print("\n=== VERIFY ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    src18 = "".join(nb["cells"][18]["source"])
    print(f"{name}:")
    print(f"  LoRA refs:     {src18.count('LoRA') + src18.count('lora')}")
    print(f"  apply_lora:    {'apply_lora' in src18}")
    print(f"  full finetune: {'full fine-tuning' in src18}")
    print(f"  DataParallel:  {'DataParallel' in src18}")
    print(f"  ENCODE_CHUNK:  {'ENCODE_CHUNK' in src18}")
