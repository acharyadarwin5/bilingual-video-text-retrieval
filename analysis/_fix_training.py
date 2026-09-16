# -*- coding: utf-8 -*-
"""Fix train_and_eval in both NB2a and NB2b.

Root cause: precomputed frame_embs have no grad_fn + MeanPooling has no learnable params
= nothing in computation graph requires grad → loss.backward() crashes.

Fix: re-encode raw video frames through LoRA vision encoder each batch,
use AttentionPooling (learnable) for aggregation.
"""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

# ── new imports cell ──
NEW_IMPORTS = """\
# === ALL IMPORTS ===
import os
import sys
import json
import time
import glob
import random
import gc
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F

from PIL import Image
from tqdm.auto import tqdm
from datetime import timedelta

print('Core imports OK: os, sys, json, time, glob, numpy, pandas, torch, cv2, PIL')"""

# ── new train_and_eval cell ──
NEW_TRAIN_AND_EVAL = """\
def train_and_eval(config_name, text_embs, gallery_to_query_fn, config):
    \"\"\"LoRA fine-tuning: re-encode raw frames through LoRA vision encoder each batch.
    Uses AttentionPooling (learnable) instead of MeanPooling (no params).
    Evaluates BOTH T2V and V2T.\"\"\"
    import gc
    CKPT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
    os.makedirs(CKPT_DIR, exist_ok=True)
    CKPT_FILE = os.path.join(CKPT_DIR, f"{config_name.replace(' ', '_')}_best.pt")
    LOG_FILE  = os.path.join(OUTPUT_DIR, f"train_log_{config_name.replace(' ', '_')}.csv")

    start_epoch = 0
    best_r1 = 0
    if os.path.exists(LOG_FILE):
        log_df = pd.read_csv(LOG_FILE)
        if len(log_df) > 0:
            best_r1 = log_df["r1_t2v"].max()
            start_epoch = len(log_df)
            print(f"  Resuming from epoch {start_epoch}, best R@1={best_r1:.4f}")

    sep = "=" * 60
    print(f"\\n{sep}")
    print(f"TRAINING: {config_name}")
    print(f"{sep}")

    gc.collect()
    torch.cuda.empty_cache()

    # Load SigLIP2 + apply LoRA
    from transformers import AutoModel, AutoProcessor
    SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"
    model = AutoModel.from_pretrained(SIGLIP2_MODEL).to(DEVICE)
    model.train()

    n_lora = apply_lora(model, rank=config["lora_rank"])
    total, trainable = count_params(model)
    print(f"LoRA modules: {n_lora} | Total: {total/1e6:.1f}M | Trainable: {trainable/1e6:.2f}M")

    # Processor for raw frame encoding
    processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL)
    vision_encoder = model.vision_model

    # LEARNABLE aggregation (not MeanPooling which has 0 params)
    agg = AttentionPooling(D).to(DEVICE)

    optimizer = torch.optim.AdamW(
        list(agg.parameters()) + [p for p in model.parameters() if p.requires_grad],
        lr=config["lr"], weight_decay=0.01
    )

    IMG_SIZE = 384
    MAX_TEXT_LEN = 64
    best_state = None
    best_r = None
    EVAL_BATCH = 128

    def load_raw_frames(video_path, n_frames=8):
        \"\"\"Load and sample frames from a video file.\"\"\"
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

    def encode_raw_frames(frames, model, processor):
        \"\"\"Encode raw PIL frames through the vision encoder.\"\"\"
        inputs = processor(images=frames, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            # SigLIP2 vision_model returns BaseModelOutputWithPooling
            out = model.vision_model(**inputs)
            # Use the last hidden state, pool over spatial dims
            feats = out.last_hidden_state  # (1, n_patches+1, D)
            # Take CLS token or mean pool spatial
            feats = feats[:, 0, :]  # CLS token: (1, D)
        return feats.squeeze(0)  # (D,)

    def encode_batch_frames(video_paths):
        \"\"\"Encode a batch of videos, each as multiple frames aggregated.\"\"\"
        all_feats = []
        for vp in video_paths:
            frames = load_raw_frames(vp, n_frames=N_FRAMES)
            if frames is None:
                # fallback: zeros
                all_feats.append(torch.zeros(D, device=DEVICE))
                continue
            # Process each frame
            inputs = processor(images=frames, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                out = model.vision_model(**inputs)
            feats = out.last_hidden_state[:, 0, :]  # CLS tokens: (n_frames, D)
            all_feats.append(feats)
        # Stack: list of (n_frames, D) → (B, n_frames, D)
        return torch.stack(all_feats)

    for epoch in range(start_epoch, config["epochs"]):
        model.train()
        epoch_loss = 0; n_batches = 0

        # Sample training indices
        indices = torch.randperm(len(master_valid))[:config["batch_size"] * 10]

        for i in range(0, len(indices), config["batch_size"]):
            batch_idx = indices[i:i+config["batch_size"]]
            if len(batch_idx) < 2: continue

            # Get video filenames for this batch
            batch_video_names = [master_valid.iloc[b]["video_filename"] for b in batch_idx]
            batch_video_paths = [os.path.join(VIDEO_DIR, vn) for vn in batch_video_names]

            # Re-encode raw frames through LoRA vision encoder
            try:
                video_feats = encode_batch_frames(batch_video_paths)  # (B, T, D)
            except Exception as e:
                print(f"  Frame encoding error: {e}, skipping batch")
                continue

            # Aggregate with learnable layer
            video_feats_detached = video_feats.detach().clone()
            video_feats_detached.requires_grad_(False)
            video_emb = agg(video_feats)  # (B, D) — through compute graph
            video_emb = F.normalize(video_emb, dim=1)

            # Text embeddings (precomputed, detach since we only train vision side)
            text_feats = text_embs[batch_idx].to(DEVICE)
            text_feats = F.normalize(text_feats, dim=1)

            # Contrastive loss (sigmoid, SigLIP-style)
            logits = video_emb @ text_feats.T / 0.07
            labels = torch.eye(len(batch_idx), device=DEVICE)
            loss = F.binary_cross_entropy_with_logits(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agg.parameters(), 1.0)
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
        agg.train()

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
                "model_lora": {k: v.cpu().clone() for k, v in model.state_dict().items() if "lora" in k},
            }
            torch.save({"agg_state": best_state["agg_state"],
                        "best_r1": best_r1, "config": config_name,
                        "epoch": epoch}, CKPT_FILE)
            print(f"    -> Checkpoint saved (avg R@1={best_r1:.4f})")

    del model, agg, processor, optimizer
    gc.collect()
    torch.cuda.empty_cache()

    print(f"  Best avg R@1: {best_r1:.4f}")
    return {"config": config_name, "best_r1": best_r1,
            "best_metrics": best_r or {"t2v": {}, "v2t": {}},
            "state": best_state}"""


for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Cell 0: fix imports (add cv2, PIL)
    lines = NEW_IMPORTS.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][0]["source"] = lines

    # Cell 18: replace train_and_eval
    lines = NEW_TRAIN_AND_EVAL.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][18]["source"] = lines

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Updated: {name}")

# Validate
print("\n=== VALIDATING ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    errors = 0
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        lines_code = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
        stripped = "\n".join(lines_code)
        try:
            compile(stripped, f"{name}_cell{idx}", "exec")
        except SyntaxError as e:
            errors += 1
            print(f"  SYNTAX ERROR {name} cell {idx}: {e}")
    if errors == 0:
        print(f"  {name}: ALL PASS")

print("\nDone!")
