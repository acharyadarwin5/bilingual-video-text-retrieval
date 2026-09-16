# -*- coding: utf-8 -*-
"""Comprehensive fix for all 6 bugs in NB2a and NB2b.
Bug A: Remove 40-sample truncation (full dataset per epoch)
Bug B: Add learnable logit_scale + logit_bias
Bug C: Bilingual randomly samples EN/NE per item
Bug D: Re-extract vision gallery through fine-tuned encoder during eval
Bug E: ast.literal_eval for CSV metrics deserialization
Bug F: pooler_output instead of last_hidden_state[:,0] for vision
"""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

# ============================================================
# NEW cell 18: train_and_eval with ALL 6 fixes
# ============================================================
NEW_CELL18_SOURCE = r'''def train_and_eval(config_name, lang_key, gallery_to_query_fn, config):
    """Fine-tune BOTH vision and text encoders with proper SigLIP2 loss.
    Fixes: full dataset, learnable logit_scale/bias, pooler_output,
    re-extracted vision gallery, bilingual random sampling."""
    import gc, math, random
    import torch.nn.functional as F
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
    print(f"TRAINING: {config_name} | lang={lang_key} | both encoders + AMP + learnable temp")
    print(f"{sep}")

    gc.collect()
    torch.cuda.empty_cache()

    from transformers import AutoModel, AutoProcessor
    SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"

    model = AutoModel.from_pretrained(SIGLIP2_MODEL).to(DEVICE)
    processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL)
    tok = processor.tokenizer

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

    # Bug B fix: learnable logit_scale and logit_bias
    logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)).to(DEVICE))
    logit_bias  = nn.Parameter(torch.tensor(-10.0).to(DEVICE))

    total, trainable = count_params(model)
    print(f"Total: {total/1e6:.1f}M | Trainable: {trainable/1e6:.1f}M (both encoders + logit_scale + logit_bias)")
    print(f"  GPU 0 VRAM: {torch.cuda.memory_allocated(0)/1e9:.1f}GB")
    if model_gpu1 is not None:
        print(f"  GPU 1 VRAM: {torch.cuda.memory_allocated(1)/1e9:.1f}GB")

    !pip install -q bitsandbytes
    import bitsandbytes as bnb

    pretrained_params = list(model.parameters())
    agg_params = list(agg.parameters())
    # Bug B: add logit_scale and logit_bias as new learnable params
    extra_params = [logit_scale, logit_bias]

    optimizer = bnb.optim.AdamW8bit([
        {"params": pretrained_params, "lr": config["lr"], "weight_decay": 0.0},
        {"params": agg_params, "lr": config["lr"] * 10, "weight_decay": 0.01},
        {"params": extra_params, "lr": config["lr"] * 10, "weight_decay": 0.0},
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

    def encode_video_batch(video_paths, use_finetuned_vision=True):
        """Encode video frames. If use_finetuned_vision=False, uses GPU1 frozen copy."""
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

        # Bug F fix: use pooler_output (MAP head) instead of last_hidden_state[:,0]
        if model_gpu1 is not None and total_frames_count >= 2:
            if use_finetuned_vision:
                model_gpu1.load_state_dict(model.vision_model.state_dict())
            mid = total_frames_count // 2
            chunk_gpu0 = all_frames[:mid].to(DEVICE)
            chunk_gpu1 = all_frames[mid:].to(torch.device("cuda:1"))
            with torch.no_grad():
                feats_gpu1 = model_gpu1(pixel_values=chunk_gpu1).pooler_output.to(DEVICE)
            feats_gpu0 = model.vision_model(pixel_values=chunk_gpu0).pooler_output
            feats = torch.cat([feats_gpu0, feats_gpu1], dim=0)
            del chunk_gpu0, chunk_gpu1, feats_gpu0, feats_gpu1
        else:
            all_feats = []
            for ci in range(0, total_frames_count, ENCODE_CHUNK):
                chunk = all_frames[ci:ci + ENCODE_CHUNK].to(DEVICE)
                out = model.vision_model(pixel_values=chunk)
                all_feats.append(out.pooler_output)
            feats = torch.cat(all_feats, dim=0)

        B = len(video_paths)
        feats = feats.view(B, N_FRAMES, -1)
        for j, valid in enumerate(valid_mask):
            if not valid:
                feats[j] = 0.0
        return feats

    def encode_text_batch(captions):
        tokens = tok(captions, padding="max_length", max_length=64,
                     truncation=True, return_tensors="pt")
        tokens = {k: v.to(DEVICE) for k, v in tokens.items()}
        out = model.text_model(**tokens)
        return out.pooler_output

    def encode_all_texts(caption_list):
        all_embs = []
        model.eval()
        with torch.no_grad():
            for bi in range(0, len(caption_list), EVAL_BATCH):
                batch_caps = caption_list[bi:bi+EVAL_BATCH]
                emb = encode_text_batch(batch_caps)
                all_embs.append(F.normalize(emb, dim=1).cpu())
        return torch.cat(all_embs, dim=0)

    def encode_gallery_finetuned(vid_list):
        """Bug D fix: re-extract gallery through fine-tuned vision encoder."""
        all_gallery = []
        model.eval()
        with torch.no_grad():
            for bi in range(0, len(vid_list), EVAL_BATCH):
                batch_vids = vid_list[bi:bi+EVAL_BATCH]
                batch_paths = [os.path.join(VIDEO_DIR, v) for v in batch_vids]
                vf = encode_video_batch(batch_paths, use_finetuned_vision=True)
                g = agg(vf.to(DEVICE)).cpu()
                all_gallery.append(F.normalize(g, dim=1))
        return torch.cat(all_gallery, dim=0)

    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        agg.train()
        epoch_loss = 0; n_batches = 0

        # Bug A fix: train on FULL dataset, no truncation
        indices = torch.randperm(len(master_valid))

        for i in range(0, len(indices), config["batch_size"]):
            batch_idx = indices[i:i+config["batch_size"]]
            if len(batch_idx) < 2: continue

            # Bug C fix: Bilingual randomly samples EN or NE per item
            if config_name == "Bilingual":
                batch_captions = []
                for b in batch_idx:
                    row = master_valid.iloc[int(b)]
                    lang = random.choice(["caption_en", "caption_ne"])
                    batch_captions.append(row[lang])
            else:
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

                # Bug B fix: proper SigLIP loss with learnable scale and bias
                scale = logit_scale.exp()
                logits = scale * (video_emb @ text_emb.T) + logit_bias
                targets = 2 * torch.eye(len(batch_idx), device=DEVICE) - 1.0
                loss = -F.logsigmoid(targets * logits).sum() / len(batch_idx)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(agg.parameters()) + [logit_scale, logit_bias], 1.0
            )
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            n_batches += 1
            del video_feats, video_emb, text_emb, logits, targets, loss
            torch.cuda.empty_cache()

        avg_loss = epoch_loss / max(n_batches, 1)

        # Bug C fix: eval captions based on config
        model.eval()
        agg.eval()
        with torch.no_grad():
            if config_name == "Bilingual":
                eval_captions = master_valid["caption_en"].tolist()
                eval_captions_ne = master_valid["caption_ne"].tolist()
                eval_text_embs_en = encode_all_texts(eval_captions)
                eval_text_embs_ne = encode_all_texts(eval_captions_ne)
                eval_text_embs = (eval_text_embs_en + eval_text_embs_ne) / 2
            else:
                eval_captions = master_valid[lang_key].tolist()
                eval_text_embs = encode_all_texts(eval_captions)

            # Bug D fix: re-extract gallery through fine-tuned vision encoder
            vid_idx_list = list(unique_vids)
            gallery = encode_gallery_finetuned(vid_idx_list)

            r_t2v = eval_t2v(eval_text_embs, gallery, gallery_to_query_fn)
            r_v2t = eval_v2t(eval_text_embs, gallery, gallery_to_query_fn)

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
                "logit_scale": logit_scale.data.cpu().clone(),
                "logit_bias": logit_bias.data.cpu().clone(),
            }
            torch.save({"agg_state": best_state["agg_state"],
                        "model_state": best_state["model_state"],
                        "logit_scale": best_state["logit_scale"],
                        "logit_bias": best_state["logit_bias"],
                        "best_r1": best_r1, "config": config_name,
                        "epoch": epoch}, CKPT_FILE)
            print(f"    -> Checkpoint saved (avg R@1={best_r1:.4f})")

    del model, agg, processor, tok, optimizer, scaler, logit_scale, logit_bias
    if model_gpu1 is not None:
        del model_gpu1
    gc.collect()
    torch.cuda.empty_cache()

    print(f"  Best avg R@1: {best_r1:.4f}")
    return {"config": config_name, "best_r1": best_r1,
            "best_metrics": best_r or {"t2v": {}, "v2t": {}},
            "state": best_state}'''

# ============================================================
# NEW cell 19: dispatch with bilingual fix
# ============================================================
NEW_CELL19_SOURCE = r'''# -- run fine-tuning configs --
import random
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

# ============================================================
# NEW cell 21: combined results with ast.literal_eval fix
# ============================================================
NEW_CELL21_SOURCE = r'''# -- combine frozen + fine-tuned results --
import ast

frozen_df = pd.read_csv(os.path.join(OUTPUT_DIR, "agg_part1_comparison.csv"))
frozen_df["stage"] = "frozen"

ft_results_df = pd.read_csv(os.path.join(OUTPUT_DIR, "finetune_part1_results.csv")) if os.path.exists(os.path.join(OUTPUT_DIR, "finetune_part1_results.csv")) else pd.DataFrame()
for _, row in ft_results_df.iterrows():
    row_dict = row.to_dict()
    lang = row_dict.get("config", "").split("-")[0].upper()
    for task, metrics_key in [("T2V", "t2v"), ("V2T", "v2t")]:
        metrics = row_dict.get("best_metrics", {})
        # Bug E fix: properly deserialize stringified dict
        if isinstance(metrics, str):
            try:
                metrics = ast.literal_eval(metrics)
            except (ValueError, SyntaxError):
                metrics = {}
        if isinstance(metrics, dict) and metrics_key in metrics:
            m = metrics[metrics_key]
        else:
            m = {"R@1": row_dict.get("best_r1", 0)}
        out_row = {"method": row_dict["config"], "language": lang, "task": task,
                    "stage": "finetuned", "R@1": m.get("R@1", 0),
                    "R@5": m.get("R@5", 0), "R@10": m.get("R@10", 0),
                    "mAP": m.get("mAP", 0), "nDCG@10": m.get("nDCG@10", 0),
                    "MRR": m.get("MRR", 0), "MAP@10": m.get("MAP@10", 0),
                    "HITS@1": m.get("HITS@1", 0)}
        frozen_df = pd.concat([frozen_df, pd.DataFrame([out_row])], ignore_index=True)

print("=" * 80)
print("COMBINED RESULTS (frozen + fine-tuned)")
print("=" * 80)
display_cols = ["method", "language", "stage", "task", "R@1", "R@5", "R@10", "mAP", "nDCG@10", "MRR", "MAP@10", "HITS@1"]
available = [c for c in display_cols if c in frozen_df.columns]
print(frozen_df[available].to_string(index=False))

frozen_df.to_csv(os.path.join(OUTPUT_DIR, "final_part1_results.csv"), index=False)
print(f"\nSaved: final_part1_results.csv")'''


def fix_notebook(name):
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Find and replace cell 18 (train_and_eval)
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "def train_and_eval(" in src:
            lines = NEW_CELL18_SOURCE.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            nb["cells"][idx]["source"] = lines
            print(f"  Replaced cell {idx} (train_and_eval) in {name}")
            break

    # Find and replace cell 19 (run fine-tuning configs)
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "# -- run fine-tuning configs --" in src:
            lines = NEW_CELL19_SOURCE.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            nb["cells"][idx]["source"] = lines
            print(f"  Replaced cell {idx} (dispatch) in {name}")
            break

    # Find and replace cell 21 (combined results)
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "# -- combine frozen + fine-tuned results --" in src:
            lines = NEW_CELL21_SOURCE.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            nb["cells"][idx]["source"] = lines
            print(f"  Replaced cell {idx} (combined results) in {name}")
            break

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Saved {name}")


# ============================================================
# Fix both notebooks
# ============================================================
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    print(f"\n--- Fixing {name} ---")
    fix_notebook(name)

# ============================================================
# Validate syntax
# ============================================================
print("\n=== VALIDATING SYNTAX ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    errors = []
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        lines_code = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
        try:
            compile("\n".join(lines_code), f"{name}_c{idx}", "exec")
        except SyntaxError as e:
            errors.append(f"  cell {idx}: {e}")
    if errors:
        for e in errors:
            print(f"  ERROR {name}: {e}")
    else:
        print(f"  {name}: OK")

# ============================================================
# Verify all 6 fixes present
# ============================================================
print("\n=== VERIFYING FIXES ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        full = f.read()

    checks = {
        "A-no_truncation": "batch_size * 10" not in full,
        "B-logit_scale": "logit_scale = nn.Parameter" in full,
        "B-logit_bias": "logit_bias  = nn.Parameter" in full,
        "B-siglip_loss": "logsigmoid" in full,
        "C-bilingual_choice": 'random.choice(["caption_en", "caption_ne"])' in full,
        "D-reextract_gallery": "encode_gallery_finetuned" in full,
        "E-ast_literal_eval": "ast.literal_eval" in full,
        "F-pooler_output_vision": full.count("pooler_output") >= 2,
    }

    all_ok = True
    for label, ok in checks.items():
        status = "OK" if ok else "MISSING"
        if not ok:
            all_ok = False
        print(f"  {name} {label}: {status}")
    if all_ok:
        print(f"  {name}: ALL 6 FIXES VERIFIED")
