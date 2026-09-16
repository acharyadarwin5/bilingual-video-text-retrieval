# -*- coding: utf-8 -*-
"""
Build NB2a (methods 1-7) and NB2b (methods 8-12).
Each notebook: T2V + V2T, frozen + fine-tuned for ALL its methods.
Loads NB1 embeddings. No re-extraction.
"""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"
OUT_A = os.path.join(DIR, "02a_aggregation_comparison.ipynb")
OUT_B = os.path.join(DIR, "02b_finetuning_eval.ipynb")

with open(os.path.join(DIR, "02_aggregation_finetuning_eval.ipynb"), "r", encoding="utf-8") as f:
    nb_orig = json.load(f)
cells = nb_orig["cells"]

def cell_src(idx):
    c = cells[idx]
    return "".join(c["source"]) if isinstance(c["source"], list) else c["source"]

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code(lines):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}

def code_str(s):
    lines = s.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    return code(lines)

def make_nb(cells_list):
    return {"cells": cells_list, "metadata": nb_orig["metadata"],
            "nbformat": nb_orig["nbformat"], "nbformat_minor": nb_orig["nbformat_minor"]}

def validate(name, nb):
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
            print(f"    Line: {lines[e.lineno-1][:100] if e.lineno and e.lineno <= len(lines) else '?'}")
    if errors == 0:
        print(f"  {name}: ALL PASS ({len(nb['cells'])} cells)")
    else:
        print(f"  {name}: {errors} ERRORS")


# ═══════════════════════════════════════════════════════════════
# Common cells extracted from original NB2
# ═══════════════════════════════════════════════════════════════

IMPORTS = cell_src(0)
PATH_SETUP = cell_src(3)
GPU_SETUP = cell_src(4)
METRICS = cell_src(7)
COMPUTE_CONFIG = cell_src(13)
CHECK_TIME = cell_src(15)
LORA_IMPL = cell_src(16)

# Fix GPU setup to use total_memory not total_mem
GPU_SETUP = GPU_SETUP.replace("total_mem", "total_memory")

LOAD_EMBED = r"""# -- load cached embeddings from NB1 (must exist) --
MASTER_CSV_PATH = MASTER_CSV
FRAME_EMB  = os.path.join(OUTPUT_DIR, "siglip2_frame_embs.pt")
FRAME_IDS  = os.path.join(OUTPUT_DIR, "siglip2_frame_ids.json")
TEXT_EN_EMB = os.path.join(OUTPUT_DIR, "siglip2_text_en_embs.pt")
TEXT_NE_EMB = os.path.join(OUTPUT_DIR, "siglip2_text_ne_embs.pt")

assert all(os.path.exists(f) for f in [MASTER_CSV_PATH, FRAME_EMB, FRAME_IDS, TEXT_EN_EMB, TEXT_NE_EMB]), \
    "NB1 outputs not found! Run NB1 first and upload outputs as a Kaggle dataset."

master     = pd.read_csv(MASTER_CSV_PATH)
frame_embs = torch.load(FRAME_EMB, map_location="cpu")
frame_ids  = json.load(open(FRAME_IDS))
text_en    = torch.load(TEXT_EN_EMB, map_location="cpu")
text_ne    = torch.load(TEXT_NE_EMB, map_location="cpu")

print(f"Loaded: {len(master):,} caption pairs, {len(frame_ids)} videos")
print(f"  Frames: {frame_embs.shape} | EN: {text_en.shape} | NE: {text_ne.shape}")"""

INDEX_STRUCT = r"""# -- build index structures --
vid_lookup = {v: i for i, v in enumerate(frame_ids)}
master_valid = master[master["video_filename"].isin(vid_lookup)].reset_index(drop=True)
vid_indices  = np.array([vid_lookup[v] for v in master_valid["video_filename"]])
unique_vids  = np.unique(vid_indices)

N_VIDS   = len(unique_vids)
N_FRAMES = frame_embs.shape[1]
D        = frame_embs.shape[2]

gallery_mean = frame_embs[unique_vids].mean(dim=1)
gallery_mean = F.normalize(gallery_mean, dim=1)

gallery_to_query = {}
for q_idx, v_idx in enumerate(vid_indices):
    g_pos = int(np.searchsorted(unique_vids, v_idx))
    gallery_to_query.setdefault(g_pos, []).append(q_idx)

print(f"Gallery: {N_VIDS} videos | Frames: {N_FRAMES} | Dim: {D}")"""


# ═══════════════════════════════════════════════════════════════
# Aggregation methods loaded from file (avoids triple-quote issues)
# ═══════════════════════════════════════════════════════════════

# We define methods directly to avoid string escaping issues
# Part 1: methods 1-7
METHODS_PART1 = """\
# -- aggregation methods (Part 1: methods 1-7) --
import torch.nn as nn

class MeanPooling(nn.Module):
    def forward(self, frame_embs, **kw):
        return frame_embs.mean(dim=1)

class MaxPooling(nn.Module):
    def forward(self, frame_embs, **kw):
        return frame_embs.max(dim=1).values

class AttentionPooling(nn.Module):
    def __init__(self, d_model, n_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, frame_embs, **kw):
        out, _ = self.attn(frame_embs, frame_embs, frame_embs)
        return self.norm(out.mean(dim=1))

class TemporalTransformer(nn.Module):
    def __init__(self, d_model, n_layers=2, n_heads=4):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model, n_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers)
        self.pos_embed = nn.Parameter(torch.randn(1, 32, d_model) * 0.02)

    def forward(self, frame_embs, **kw):
        T = frame_embs.shape[1]
        x = frame_embs + self.pos_embed[:, :T, :]
        x = self.transformer(x)
        return x.mean(dim=1)

class XPool(nn.Module):
    def __init__(self, d_model, proj_dim=256):
        super().__init__()
        self.q_proj = nn.Linear(d_model, proj_dim)
        self.k_proj = nn.Linear(d_model, proj_dim)
        self.v_proj = nn.Linear(d_model, proj_dim)
        self.norm = nn.LayerNorm(proj_dim)

    def forward(self, frame_embs, text_emb=None, **kw):
        if text_emb is None:
            return frame_embs.mean(dim=1)
        Q = self.q_proj(text_emb.unsqueeze(1))
        K = self.k_proj(frame_embs)
        V = self.v_proj(frame_embs)
        attn = torch.softmax(Q @ K.transpose(-1, -2) / (K.shape[-1] ** 0.5), dim=-1)
        r = (attn @ V).squeeze(1)
        return self.norm(r)

class TeachCLIP_AFA(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1)
        )

    def forward(self, frame_embs, **kw):
        scores = self.mlp(frame_embs).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        return (weights.unsqueeze(-1) * frame_embs).sum(dim=1)

class Conv1DPooling(nn.Module):
    def __init__(self, d_model, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size//2, groups=d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, frame_embs, **kw):
        x = frame_embs.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        return self.norm(x.mean(dim=1))

AGG_METHODS = {
    "Mean Pool": MeanPooling(),
    "Max Pool": MaxPooling(),
    "Attention Pool": AttentionPooling(D),
    "Temporal Transf": TemporalTransformer(D),
    "X-Pool": XPool(D),
    "TeachCLIP AFA": TeachCLIP_AFA(D),
    "Conv1D Pool": Conv1DPooling(D),
}
print(f"Registered {len(AGG_METHODS)} aggregation methods (Part 1)")"""

METHODS_PART2 = """\
# -- aggregation methods (Part 2: methods 8-12) --
import torch.nn as nn

class PromptSwitch(nn.Module):
    def __init__(self, d_model, n_frames=8):
        super().__init__()
        self.prompt = nn.Parameter(torch.randn(1, n_frames, n_frames, d_model) * 0.02)

    def forward(self, frame_embs, **kw):
        B, T, D = frame_embs.shape
        P = self.prompt[:, :T, :T, :]
        enhanced = frame_embs + P.mean(dim=2)
        return enhanced.mean(dim=1)

class TempMe(nn.Module):
    def __init__(self, d_model, keep_ratio=0.5):
        super().__init__()
        self.keep_ratio = keep_ratio
        self.score_net = nn.Linear(d_model, 1)

    def forward(self, frame_embs, **kw):
        scores = self.score_net(frame_embs).squeeze(-1)
        k = max(1, int(frame_embs.shape[1] * self.keep_ratio))
        topk_idx = scores.topk(k, dim=1).indices.unsqueeze(-1).expand(-1, -1, frame_embs.shape[-1])
        merged = torch.gather(frame_embs, 1, topk_idx)
        return merged.mean(dim=1)

class SaliencyWeightedAgg(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.attn = nn.Linear(d_model, 1)

    def forward(self, frame_embs, **kw):
        B, T, D = frame_embs.shape
        if T > 1:
            diffs = []
            for t in range(1, T):
                sim = F.cosine_similarity(frame_embs[:, t], frame_embs[:, t-1], dim=-1)
                diffs.append(1 - sim)
            motion = torch.stack(diffs, dim=1)
            motion = torch.cat([motion[:, :1], motion], dim=1)
        else:
            motion = torch.ones(B, 1, device=frame_embs.device)
        attn_scores = self.attn(frame_embs).squeeze(-1)
        combined = torch.softmax(motion + attn_scores, dim=1)
        return (combined.unsqueeze(-1) * frame_embs).sum(dim=1)

class HierarchicalContrast(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.level_weights = nn.Parameter(torch.ones(3) / 3)

    def forward(self, frame_embs, text_emb=None, **kw):
        B, T, D = frame_embs.shape
        if text_emb is None:
            return frame_embs.mean(dim=1)
        video_repr = frame_embs.mean(dim=1)
        seg_size = max(1, T // 2)
        seg1 = frame_embs[:, :seg_size].mean(dim=1)
        seg2 = frame_embs[:, seg_size:].mean(dim=1)
        segment_repr = (seg1 + seg2) / 2
        text_norm = F.normalize(text_emb, dim=-1)
        frame_norm = F.normalize(frame_embs, dim=-1)
        sim = (frame_norm @ text_norm.unsqueeze(-1)).squeeze(-1)
        frame_weights = torch.softmax(sim, dim=1)
        frame_repr = (frame_weights.unsqueeze(-1) * frame_embs).sum(dim=1)
        w = torch.softmax(self.level_weights, dim=0)
        return w[0] * video_repr + w[1] * segment_repr + w[2] * frame_repr

class VideoColBERT(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, frame_embs, text_emb=None, **kw):
        projected = self.proj(frame_embs)
        if text_emb is None:
            return projected.mean(dim=1)
        text_norm = F.normalize(text_emb, dim=-1).unsqueeze(1)
        frame_norm = F.normalize(projected, dim=-1)
        maxsim = (frame_norm @ text_norm.transpose(-1, -2)).max(dim=1).values
        return maxsim

class MotionSaliencyTransformer(nn.Module):
    def __init__(self, d_model, n_heads=4):
        super().__init__()
        self.motion_attn = nn.Linear(d_model, 1)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=1)

    def forward(self, frame_embs, **kw):
        B, T, D = frame_embs.shape
        if T > 1:
            diffs = []
            for t in range(1, T):
                sim = F.cosine_similarity(frame_embs[:, t], frame_embs[:, t-1], dim=-1)
                diffs.append(1 - sim)
            motion = torch.stack(diffs, dim=1)
            motion = torch.cat([motion[:, :1], motion], dim=1)
        else:
            motion = torch.zeros(B, 1, device=frame_embs.device)
        attn_scores = self.motion_attn(frame_embs).squeeze(-1)
        combined = torch.softmax(motion + attn_scores, dim=1)
        x = (combined.unsqueeze(-1) * frame_embs)
        x = self.transformer(x)
        return x.mean(dim=1)

AGG_METHODS = {
    "PromptSwitch": PromptSwitch(D),
    "TempMe": TempMe(D, keep_ratio=0.5),
    "Saliency-Weighted": SaliencyWeightedAgg(D),
    "Hierarchical": HierarchicalContrast(D),
    "Video-ColBERT": VideoColBERT(D),
    "Motion-Transf": MotionSaliencyTransformer(D),
}
print(f"Registered {len(AGG_METHODS)} aggregation methods (Part 2)")"""


# ═══════════════════════════════════════════════════════════════
# Evaluation cell template (both T2V + V2T)
# ═══════════════════════════════════════════════════════════════

def eval_cell(csv_name):
    return [
        "# -- evaluate all methods (T2V + V2T) --\n",
        "AGG_CSV = os.path.join(OUTPUT_DIR, \"" + csv_name + "\")\n",
        "all_rows = []\n",
        "completed_methods = set()\n",
        "\n",
        "if os.path.exists(AGG_CSV):\n",
        "    existing = pd.read_csv(AGG_CSV)\n",
        "    all_rows = existing.to_dict(\"records\")\n",
        "    completed_methods = set(existing[\"method\"].unique())\n",
        "    print(f\"Resuming: {len(completed_methods)} methods already completed\")\n",
        "\n",
        "for name, agg_module in AGG_METHODS.items():\n",
        "    if name in completed_methods:\n",
        "        print(f\"  Skipping {name} (already done)\")\n",
        "        continue\n",
        "    agg_module.eval()\n",
        "    with torch.no_grad():\n",
        "        vid_gallery = agg_module(frame_embs[unique_vids])\n",
        "        vid_gallery = F.normalize(vid_gallery, dim=1)\n",
        "\n",
        "        for lang, text_embs_lang, lang_name in [(\"en\", text_en, \"EN\"), (\"ne\", text_ne, \"NE\")]:\n",
        "            # T2V\n",
        "            r = eval_t2v(text_embs_lang, vid_gallery, gallery_to_query)\n",
        "            r[\"method\"] = name; r[\"language\"] = lang_name; r[\"task\"] = \"T2V\"\n",
        "            all_rows.append(r)\n",
        "            r_str = \" | \".join(f\"{k}={v:.4f}\" for k, v in sorted(r.items())\n",
        "                               if k not in (\"method\", \"language\", \"task\"))\n",
        "            print(f\"{name:20s} | {lang_name} | T2V | {r_str}\")\n",
        "            # V2T\n",
        "            r = eval_v2t(text_embs_lang, vid_gallery, gallery_to_query)\n",
        "            r[\"method\"] = name; r[\"language\"] = lang_name; r[\"task\"] = \"V2T\"\n",
        "            all_rows.append(r)\n",
        "            r_str = \" | \".join(f\"{k}={v:.4f}\" for k, v in sorted(r.items())\n",
        "                               if k not in (\"method\", \"language\", \"task\"))\n",
        "            print(f\"{name:20s} | {lang_name} | V2T | {r_str}\")\n",
        "\n",
        "    pd.DataFrame(all_rows).to_csv(AGG_CSV, index=False)\n",
        "    time_report(name)\n",
        "\n",
        "print(f\"\\nSaved: {AGG_CSV}\")\n",
        "agg_comp = pd.read_csv(AGG_CSV)\n",
        "display_cols = [\"method\", \"language\", \"task\", \"R@1\", \"R@5\", \"R@10\", \"mAP\", \"nDCG@10\"]\n",
        "available = [c for c in display_cols if c in agg_comp.columns]\n",
        "print(agg_comp[available].to_string(index=False))",
    ]


# ═══════════════════════════════════════════════════════════════
# train_and_eval (both T2V + V2T)
# ═══════════════════════════════════════════════════════════════

TRAIN_EVAL_LINES = [
    "def train_and_eval(config_name, text_embs, gallery_to_query_fn, config):\n",
    "    import gc\n",
    '    CKPT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")\n',
    "    os.makedirs(CKPT_DIR, exist_ok=True)\n",
    '    CKPT_FILE = os.path.join(CKPT_DIR, f"{config_name.replace(chr(32), chr(95))}_best.pt")\n',
    '    LOG_FILE  = os.path.join(OUTPUT_DIR, f"train_log_{config_name.replace(chr(32), chr(95))}.csv")\n',
    "\n",
    "    start_epoch = 0\n",
    "    best_r1 = 0\n",
    "    if os.path.exists(LOG_FILE):\n",
    "        log_df = pd.read_csv(LOG_FILE)\n",
    "        if len(log_df) > 0:\n",
    '            best_r1 = log_df["r1_t2v"].max()\n',
    "            start_epoch = len(log_df)\n",
    '            print(f"  Resuming from epoch {start_epoch}, best R@1={best_r1:.4f}")\n',
    "\n",
    '    sep = "=" * 60\n',
    "    print(f\"\\n{sep}\")\n",
    "    print(f\"TRAINING: {config_name}\")\n",
    "    print(f\"{sep}\")\n",
    "\n",
    "    gc.collect()\n",
    "    torch.cuda.empty_cache()\n",
    "\n",
    "    from transformers import AutoModel\n",
    '    SIGLIP2_MODEL = "google/siglip2-so400m-patch14-384"\n',
    "    model = AutoModel.from_pretrained(SIGLIP2_MODEL).to(DEVICE)\n",
    "    model.train()\n",
    "\n",
    "    n_lora = apply_lora(model, rank=config[\"lora_rank\"])\n",
    "    total, trainable = count_params(model)\n",
    '    print(f"LoRA modules: {n_lora} | Total: {total/1e6:.1f}M | Trainable: {trainable/1e6:.2f}M")\n',
    "\n",
    "    agg = MeanPooling().to(DEVICE)\n",
    "\n",
    "    optimizer = torch.optim.AdamW(\n",
    "        [p for p in model.parameters() if p.requires_grad] + list(agg.parameters()),\n",
    "        lr=config[\"lr\"], weight_decay=0.01\n",
    "    )\n",
    "\n",
    "    best_state = None\n",
    "    best_r = None\n",
    "    EVAL_BATCH = 128\n",
    "\n",
    "    for epoch in range(start_epoch, config[\"epochs\"]):\n",
    "        model.train()\n",
    "        epoch_loss = 0; n_batches = 0\n",
    "        indices = torch.randperm(len(master_valid))[:config[\"batch_size\"] * 10]\n",
    "\n",
    "        for i in range(0, len(indices), config[\"batch_size\"]):\n",
    "            batch_idx = indices[i:i+config[\"batch_size\"]]\n",
    "            if len(batch_idx) < 2: continue\n",
    '            batch_vids = [vid_indices[b] for b in batch_idx]\n',
    "            batch_frames = frame_embs[batch_vids].to(DEVICE)\n",
    "            video_emb = agg(batch_frames)\n",
    "            video_emb = F.normalize(video_emb, dim=1)\n",
    "            text_feats = text_embs[batch_idx].to(DEVICE)\n",
    "            text_feats = F.normalize(text_feats, dim=1)\n",
    "            logits = video_emb @ text_feats.T / 0.07\n",
    "            labels = torch.eye(len(batch_idx), device=DEVICE)\n",
    "            loss = F.binary_cross_entropy_with_logits(logits, labels)\n",
    "            optimizer.zero_grad()\n",
    "            loss.backward()\n",
    "            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n",
    "            optimizer.step()\n",
    "            epoch_loss += loss.item()\n",
    "            n_batches += 1\n",
    "            del batch_frames, video_emb, text_feats, logits, labels, loss\n",
    "            torch.cuda.empty_cache()\n",
    "\n",
    "        avg_loss = epoch_loss / max(n_batches, 1)\n",
    "\n",
    "        model.eval()\n",
    "        with torch.no_grad():\n",
    "            vid_idx_list = list(unique_vids)\n",
    "            all_gallery = []\n",
    "            for bi in range(0, len(vid_idx_list), EVAL_BATCH):\n",
    "                batch_vid = vid_idx_list[bi:bi+EVAL_BATCH]\n",
    "                g = agg(frame_embs[batch_vid].to(DEVICE)).cpu()\n",
    "                all_gallery.append(F.normalize(g, dim=1))\n",
    "            gallery = torch.cat(all_gallery, dim=0)\n",
    "            r_t2v = eval_t2v(text_embs, gallery, gallery_to_query_fn)\n",
    "            r_v2t = eval_v2t(text_embs, gallery, gallery_to_query_fn)\n",
    "\n",
    '        log_row = {"epoch": epoch, "loss": avg_loss,\n',
    '                    "r1_t2v": r_t2v.get("R@1", 0), "r1_v2t": r_v2t.get("R@1", 0),\n',
    '                    "r10_t2v": r_t2v.get("R@10", 0), "r10_v2t": r_v2t.get("R@10", 0),\n',
    '                    "map_t2v": r_t2v.get("mAP", 0), "map_v2t": r_v2t.get("mAP", 0)}\n',
    "        log_df = pd.DataFrame([log_row])\n",
    "        if os.path.exists(LOG_FILE):\n",
    '            log_df.to_csv(LOG_FILE, mode="a", header=False, index=False)\n',
    "        else:\n",
    "            log_df.to_csv(LOG_FILE, index=False)\n",
    "\n",
    "        epochs = config[\"epochs\"]\n",
    '        r1_t2v = r_t2v.get("R@1", 0)\n',
    '        r1_v2t = r_v2t.get("R@1", 0)\n',
    '        print(f"  Epoch {epoch+1}/{epochs} | loss={avg_loss:.4f} | T2V R@1={r1_t2v:.4f} | V2T R@1={r1_v2t:.4f}")\n',
    "\n",
    "        avg_r1 = (r1_t2v + r1_v2t) / 2\n",
    "        if avg_r1 > best_r1:\n",
    "            best_r1 = avg_r1\n",
    '            best_r = {"t2v": r_t2v, "v2t": r_v2t}\n',
    "            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}\n",
    '            torch.save({"model_state": best_state, "best_r1": best_r1,\n',
    '                        "config": config_name, "epoch": epoch}, CKPT_FILE)\n',
    '            print(f"    -> Checkpoint saved (avg R@1={best_r1:.4f})")\n',
    "\n",
    "    del model, agg, optimizer\n",
    "    gc.collect()\n",
    "    torch.cuda.empty_cache()\n",
    "\n",
    "    print(f\"  Best avg R@1: {best_r1:.4f}\")\n",
    '    return {"config": config_name, "best_r1": best_r1, "best_metrics": best_r or {"t2v": {}, "v2t": {}}, "state": best_state}',
]


# ═══════════════════════════════════════════════════════════════
# run configs cell
# ═══════════════════════════════════════════════════════════════

def run_configs_cell(csv_name):
    return [
        "# -- run fine-tuning configs --\n",
        "ft_results = []\n",
        "FT_CSV = os.path.join(OUTPUT_DIR, \"" + csv_name + "\")\n",
        "\n",
        "if os.path.exists(FT_CSV):\n",
        '    ft_df_saved = pd.read_csv(FT_CSV)\n',
        "    for _, row in ft_df_saved.iterrows():\n",
        "        ft_results.append(row.to_dict())\n",
        '    print(f"Resuming: {len(ft_results)} configs already completed")\n',
        "\n",
        'done_configs = {r.get("config", "") for r in ft_results}\n',
        "\n",
        'configs_to_run = ["EN-only", "NE-only", "Bilingual"]\n',
        "for cfg_name in configs_to_run:\n",
        "    if cfg_name in done_configs:\n",
        '        print(f"Skipping {cfg_name} (already done)")\n',
        "        continue\n",
        '    if cfg_name == "EN-only":\n',
        "        result = train_and_eval(\"EN-only\", text_en, gallery_to_query, config)\n",
        '    elif cfg_name == "NE-only":\n',
        "        result = train_and_eval(\"NE-only\", text_ne, gallery_to_query, config)\n",
        '    elif cfg_name == "Bilingual":\n',
        "        result = train_and_eval(\"Bilingual\", text_en, gallery_to_query, config)\n",
        "    ft_results.append(result)\n",
        '    ft_save = [{k: v for k, v in r.items() if k != "state"} for r in ft_results]\n',
        "    pd.DataFrame(ft_save).to_csv(FT_CSV, index=False)\n",
        '    time_report(f"finetune {cfg_name}")\n',
        "    if remaining_hours() < 0.5:\n",
        '        print("Time nearly up -- skipping remaining configs")\n',
        "        break",
    ]


# ═══════════════════════════════════════════════════════════════
# combine results cell
# ═══════════════════════════════════════════════════════════════

def combine_cell(agg_csv, ft_csv, final_csv):
    return [
        "# -- combine frozen + fine-tuned results --\n",
        "frozen_df = pd.read_csv(os.path.join(OUTPUT_DIR, \"" + agg_csv + "\"))\n",
        'frozen_df["stage"] = "frozen"\n',
        "\n",
        "ft_results_df = pd.read_csv(os.path.join(OUTPUT_DIR, \"" + ft_csv + "\")) if os.path.exists(os.path.join(OUTPUT_DIR, \"" + ft_csv + "\")) else pd.DataFrame()\n",
        "for _, row in ft_results_df.iterrows():\n",
        "    row_dict = row.to_dict()\n",
        '    lang = row_dict.get("config", "").split("-")[0].upper()\n',
        '    for task, metrics_key in [("T2V", "t2v"), ("V2T", "v2t")]:\n',
        '        metrics = row_dict.get("best_metrics", {})\n',
        "        if isinstance(metrics, dict) and metrics_key in metrics:\n",
        "            m = metrics[metrics_key]\n",
        "        else:\n",
        '            m = {"R@1": row_dict.get("best_r1", 0)}\n',
        '        out_row = {"method": row_dict["config"], "language": lang, "task": task,\n',
        '                    "stage": "finetuned", "R@1": m.get("R@1", 0),\n',
        '                    "R@5": m.get("R@5", 0), "R@10": m.get("R@10", 0),\n',
        '                    "mAP": m.get("mAP", 0), "nDCG@10": m.get("nDCG@10", 0),\n',
        '                    "MRR": m.get("MRR", 0), "MAP@10": m.get("MAP@10", 0),\n',
        '                    "HITS@1": m.get("HITS@1", 0)}\n',
        "        frozen_df = pd.concat([frozen_df, pd.DataFrame([out_row])], ignore_index=True)\n",
        "\n",
        'print("=" * 80)\n',
        'print("COMBINED RESULTS (frozen + fine-tuned)")\n',
        'print("=" * 80)\n',
        'display_cols = ["method", "language", "stage", "task", "R@1", "R@5", "R@10", "mAP", "nDCG@10", "MRR", "MAP@10", "HITS@1"]\n',
        "available = [c for c in display_cols if c in frozen_df.columns]\n",
        "print(frozen_df[available].to_string(index=False))\n",
        "\n",
        "frozen_df.to_csv(os.path.join(OUTPUT_DIR, \"" + final_csv + "\"), index=False)\n",
        'print(f"\\nSaved: ' + final_csv + '")',
    ]


# ═══════════════════════════════════════════════════════════════
# BUILD NB2a (Part 1: methods 1-7)
# ═══════════════════════════════════════════════════════════════
print("=== BUILDING NB2a (methods 1-7) ===")

nb2a_cells = [
    code_str(IMPORTS),
    md("# Notebook 2a - Aggregation Methods 1-7 (T2V + V2T)\n\n"
       "**Methods**: Mean Pool, Max Pool, Attention Pool, Temporal Transformer, X-Pool, TeachCLIP AFA, Conv1D Pool\n\n"
       "Loads NB1 embeddings. Evaluates frozen + LoRA fine-tuned for both T2V and V2T.\n"
       "**Outputs**: `agg_part1_comparison.csv`, `finetune_part1_results.csv`, `final_part1_results.csv`"),
    md("## 1. Setup"),
    code_str(PATH_SETUP),
    code_str(GPU_SETUP),
    code_str(LOAD_EMBED),
    code_str(INDEX_STRUCT),
    md("## 2. Metrics"),
    code_str(METRICS),
    md("## 3. Aggregation Methods (1-7)"),
    code_str(METHODS_PART1),
    md("## 4. Frozen Evaluation (T2V + V2T)"),
    code(eval_cell("agg_part1_comparison.csv")),
    md("## 5. Dynamic VRAM & LoRA"),
    code_str(COMPUTE_CONFIG),
    md("## 6. Fine-tuning"),
    code_str(CHECK_TIME),
    code_str(LORA_IMPL),
    code(TRAIN_EVAL_LINES),
    code(run_configs_cell("finetune_part1_results.csv")),
    md("## 7. Combined Results"),
    code(combine_cell("agg_part1_comparison.csv", "finetune_part1_results.csv", "final_part1_results.csv")),
    md("## 8. Summary\n\n"
       "**Outputs**:\n"
       "| File | Description |\n"
       "|------|-------------|\n"
       "| `agg_part1_comparison.csv` | Methods 1-7 frozen, T2V + V2T |\n"
       "| `finetune_part1_results.csv` | Fine-tuning configs |\n"
       "| `final_part1_results.csv` | Combined frozen + fine-tuned |\n"
       "| `checkpoints/` | Model checkpoints |"),
]

nb2a = make_nb(nb2a_cells)
with open(OUT_A, "w", encoding="utf-8") as f:
    json.dump(nb2a, f, indent=1, ensure_ascii=False)
print(f"  Saved: {OUT_A} ({len(nb2a_cells)} cells)")


# ═══════════════════════════════════════════════════════════════
# BUILD NB2b (Part 2: methods 8-12)
# ═══════════════════════════════════════════════════════════════
print("\n=== BUILDING NB2b (methods 8-12) ===")

nb2b_cells = [
    code_str(IMPORTS),
    md("# Notebook 2b - Aggregation Methods 8-12 (T2V + V2T)\n\n"
       "**Methods**: PromptSwitch, TempMe, Saliency-Weighted, Hierarchical, Video-ColBERT, Motion-Transf\n\n"
       "Loads NB1 embeddings. Evaluates frozen + LoRA fine-tuned for both T2V and V2T.\n"
       "**Outputs**: `agg_part2_comparison.csv`, `finetune_part2_results.csv`, `final_part2_results.csv`"),
    md("## 1. Setup"),
    code_str(PATH_SETUP),
    code_str(GPU_SETUP),
    code_str(LOAD_EMBED),
    code_str(INDEX_STRUCT),
    md("## 2. Metrics"),
    code_str(METRICS),
    md("## 3. Aggregation Methods (8-12)"),
    code_str(METHODS_PART2),
    md("## 4. Frozen Evaluation (T2V + V2T)"),
    code(eval_cell("agg_part2_comparison.csv")),
    md("## 5. Dynamic VRAM & LoRA"),
    code_str(COMPUTE_CONFIG),
    md("## 6. Fine-tuning"),
    code_str(CHECK_TIME),
    code_str(LORA_IMPL),
    code(TRAIN_EVAL_LINES),
    code(run_configs_cell("finetune_part2_results.csv")),
    md("## 7. Combined Results"),
    code(combine_cell("agg_part2_comparison.csv", "finetune_part2_results.csv", "final_part2_results.csv")),
    md("## 8. Summary\n\n"
       "**Outputs**:\n"
       "| File | Description |\n"
       "|------|-------------|\n"
       "| `agg_part2_comparison.csv` | Methods 8-12 frozen, T2V + V2T |\n"
       "| `finetune_part2_results.csv` | Fine-tuning configs |\n"
       "| `final_part2_results.csv` | Combined frozen + fine-tuned |\n"
       "| `checkpoints/` | Model checkpoints |"),
]

nb2b = make_nb(nb2b_cells)
with open(OUT_B, "w", encoding="utf-8") as f:
    json.dump(nb2b, f, indent=1, ensure_ascii=False)
print(f"  Saved: {OUT_B} ({len(nb2b_cells)} cells)")


# ═══════════════════════════════════════════════════════════════
# VALIDATE
# ═══════════════════════════════════════════════════════════════
print("\n=== VALIDATING ===")
validate("NB2a", nb2a)
validate("NB2b", nb2b)
print("\nDone!")
