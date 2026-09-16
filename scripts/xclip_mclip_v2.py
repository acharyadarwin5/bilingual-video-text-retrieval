"""
xclip_mclip_v2.py
X-CLIP + M-CLIP  —  v2  (stronger cross-frame attn, 20 epochs, full metrics, HF upload)
Run: CUDA_VISIBLE_DEVICES=1 python xclip_mclip_v2.py 2>&1 | tee xclip_v2.log
"""

# ── 0. Imports ────────────────────────────────────────────────────────────────
import os, sys, json, time, glob, shutil, math, warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import gc

print(f"PyTorch  : {torch.__version__}")
print(f"CUDA     : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU      : {torch.cuda.get_device_name(0)}")
    print(f"VRAM     : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

# ── 1. Paths ──────────────────────────────────────────────────────────────────
MASTER_CSV = "/home/sure/avs/hf_data/master_dataset.csv"
VIDEO_DIR  = "/home/sure/avs/hf_data/unique_videos"
OUTPUT_DIR = "/home/sure/avs/outputs/xclip_mclip_v2"
DEVICE_ID  = 0   # CUDA_VISIBLE_DEVICES=1 remaps GPU 1 → index 0

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/checkpoints", exist_ok=True)

print(f"MASTER_CSV : {MASTER_CSV} — exists: {os.path.exists(MASTER_CSV)}")
print(f"VIDEO_DIR  : {VIDEO_DIR}  — exists: {os.path.exists(VIDEO_DIR)}")

# ── 2. Hyperparameters ────────────────────────────────────────────────────────
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0

BATCH_SIZE    = 8 if vram_gb >= 10 else 4
GRAD_ACCUM    = 4
EFF_BATCH     = BATCH_SIZE * GRAD_ACCUM
N_FRAMES      = 8
EMBED_DIM     = 512
TEMPERATURE   = 0.07

LR_HEAD       = 3e-4
EPOCHS_PHASE1 = 5
LR_ENCODER    = 5e-6    # lower than v1 to prevent phase 2 overfitting
LR_HEAD_P2    = 1e-4
EPOCHS_PHASE2 = 15
TOTAL_EPOCHS  = EPOCHS_PHASE1 + EPOCHS_PHASE2

WARMUP_EPOCHS = 2
WEIGHT_DECAY  = 0.01
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)

HF_TOKEN = os.environ.get("HF_TOKEN", "") or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
HF_REPO_NAME = "xclip-mclip-bilingual-nepali-english"
# HF_TOKEN must be set via environment variable: export HF_TOKEN=hf_xxx

print(f"BATCH_SIZE={BATCH_SIZE}, EFF_BATCH={EFF_BATCH}")
print(f"TOTAL_EPOCHS={TOTAL_EPOCHS} ({EPOCHS_PHASE1} frozen + {EPOCHS_PHASE2} full)")

# ── 3. Dependencies ───────────────────────────────────────────────────────────
import subprocess
def pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)

pip("multilingual-clip", "transformers>=4.20", "opencv-python-headless",
    "decord", "ftfy", "regex", "einops", "huggingface_hub")
pip("git+https://github.com/openai/CLIP.git")
print("Deps installed.")

# ── 4. M-CLIP (manual load) ───────────────────────────────────────────────────
from transformers import XLMRobertaModel, AutoTokenizer
from huggingface_hub import hf_hub_download

MCLIP_REPO = "M-CLIP/XLM-Roberta-Large-Vit-B-32"

class MCLIPWrapper(nn.Module):
    def __init__(self, backbone, in_dim=1024, out_dim=512):
        super().__init__()
        self.transformer = backbone
        self.LinearTransformation = nn.Linear(in_dim, out_dim)

    def forward(self, texts, tokenizer, device=None):
        if device is None:
            device = next(self.parameters()).device
        enc = tokenizer(texts, return_tensors="pt", padding=True,
                        truncation=True, max_length=77).to(device)
        out = self.transformer(**enc)
        cls = out.last_hidden_state[:, 0, :]
        return self.LinearTransformation(cls)

print("Loading XLM-Roberta-Large...")
_backbone       = XLMRobertaModel.from_pretrained("xlm-roberta-large")
mclip_tokenizer = AutoTokenizer.from_pretrained(MCLIP_REPO)
mclip_model     = MCLIPWrapper(_backbone, 1024, 512)

print("Loading M-CLIP linear weights...")
_wpath     = hf_hub_download(MCLIP_REPO, "pytorch_model.bin")
_state     = torch.load(_wpath, map_location="cpu", weights_only=False)
_lin_state = {k.replace("LinearTransformation.", ""): v
              for k, v in _state.items() if "LinearTransformation" in k}
mclip_model.LinearTransformation.load_state_dict(_lin_state)
mclip_model.eval()

with torch.no_grad():
    _e = mclip_model.forward(["Running.", "दौडिरहेको।"], mclip_tokenizer)
print(f"M-CLIP ready. Shape={_e.shape}  EN/NE sim={F.cosine_similarity(_e[0:1],_e[1:2]).item():.4f}")

# ── 5. CLIP visual backbone ───────────────────────────────────────────────────
import clip as openai_clip
print("Loading CLIP ViT-B/32...")
_clip_model, _ = openai_clip.load("ViT-B/32", device="cpu", jit=False)
clip_visual     = _clip_model.visual.float()
del _clip_model; gc.collect()
print(f"CLIP visual: dim={clip_visual.output_dim}")

# ── 6. X-CLIP + M-CLIP model ─────────────────────────────────────────────────
class CrossFrameAttention(nn.Module):
    """X-CLIP cross-frame attention: each frame attends to all other frames."""
    def __init__(self, dim, n_heads=8, n_layers=4, dropout=0.1):
        super().__init__()
        self.pos  = nn.Embedding(128, dim)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=dim*4,
            dropout=dropout, batch_first=True, norm_first=True)
        self.tf   = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):           # (B, T, D)
        B, T, D = x.shape
        pos = self.pos(torch.arange(T, device=x.device)).unsqueeze(0)
        return self.norm(self.tf(x + pos))   # (B, T, D)


class VideoSpecificPrompts(nn.Module):
    """X-CLIP: generate text-conditioned prompts, then let video attend to them."""
    def __init__(self, dim, n_prompts=8):
        super().__init__()
        self.n = n_prompts
        self.gen  = nn.Sequential(
            nn.Linear(dim, dim*2), nn.GELU(), nn.Linear(dim*2, dim*n_prompts))
        self.attn = nn.MultiheadAttention(dim, 8, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, vf, tf):      # vf:(B,T,D), tf:(B,D)
        B, T, D = vf.shape
        prompts = self.gen(tf).view(B, self.n, D)  # (B, P, D)
        out, _  = self.attn(vf, prompts, prompts)
        return self.norm(vf + out)


class LearnedTemporalPool(nn.Module):
    """Learned weighted pooling over frames (X-CLIP attention pooling)."""
    def __init__(self, dim):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attn  = nn.MultiheadAttention(dim, 8, dropout=0.1, batch_first=True)
        self.norm  = nn.LayerNorm(dim)

    def forward(self, x):           # (B, T, D)
        q   = self.query.expand(x.shape[0], -1, -1)   # (B, 1, D)
        out, _ = self.attn(q, x, x)                   # (B, 1, D)
        return self.norm(out.squeeze(1))               # (B, D)


class XCLIPMCLIPv2(nn.Module):
    """
    X-CLIP adapted for video-text retrieval with M-CLIP text encoder.
    Key components:
      - Cross-frame attention (4-layer Transformer over frames)
      - Video-specific text-conditioned prompts (X-CLIP innovation)
      - Learned temporal pooling (vs simple meanP)
    """
    def __init__(self, visual, mclip, embed_dim=512, n_frames=8, temp=0.07):
        super().__init__()
        self.visual    = visual
        self.mclip     = mclip
        self.cross_fa  = CrossFrameAttention(embed_dim, n_heads=8, n_layers=4)
        self.vsp       = VideoSpecificPrompts(embed_dim, n_prompts=8)
        self.pool      = LearnedTemporalPool(embed_dim)
        self.vid_proj  = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU(),
                                       nn.Linear(embed_dim, embed_dim))
        self.scale     = nn.Parameter(torch.ones([]) * math.log(1 / temp))

    def encode_text(self, texts, tok):
        feats = self.mclip.forward(texts, tok, device=DEVICE).float()
        return F.normalize(feats, dim=-1)

    def _extract_frames(self, frames):
        B, T, C, H, W = frames.shape
        f = frames.view(B*T, C, H, W).to(DEVICE)
        with torch.amp.autocast("cuda"):
            feats = self.visual(f.half()).float()   # (B*T, D)
        return feats.view(B, T, -1)                 # (B, T, D)

    def encode_video(self, frames):
        """Unconditional video encoding (for gallery building during eval)."""
        vf = self._extract_frames(frames)           # (B, T, D)
        vf = self.cross_fa(vf)                      # cross-frame attn
        vf = self.pool(vf)                          # (B, D)
        vf = self.vid_proj(vf)
        return F.normalize(vf, dim=-1)

    def encode_video_conditioned(self, frames, text_feat):
        """Text-conditioned video encoding — X-CLIP's key innovation."""
        vf = self._extract_frames(frames)
        vf = self.vsp(vf, text_feat)               # video-specific prompts
        vf = self.cross_fa(vf)
        vf = self.pool(vf)
        vf = self.vid_proj(vf)
        return F.normalize(vf, dim=-1)

    def logits(self, tf, vf):
        s = self.scale.exp().clamp(max=100)
        return s * (tf @ vf.T), s * (vf @ tf.T)

    def forward(self, texts, frames, tok, use_prompts=True):
        tf = self.encode_text(texts, tok)
        if use_prompts:
            vf = self.encode_video_conditioned(frames, tf.detach())
        else:
            vf = self.encode_video(frames)
        return self.logits(tf, vf)


model = XCLIPMCLIPv2(clip_visual, mclip_model, EMBED_DIM, N_FRAMES).to(DEVICE)
n_p   = sum(p.numel() for p in model.parameters()) / 1e6
print(f"X-CLIP+MCLIP v2: {n_p:.1f}M params")
if torch.cuda.is_available():
    print(f"VRAM used: {torch.cuda.memory_allocated(DEVICE)/1e9:.2f} GB")

# ── 7. Dataset (same as CLIP4Clip v2) ────────────────────────────────────────
try:
    from decord import VideoReader, cpu as dcpu
    USE_DECORD = True
except ImportError:
    USE_DECORD = False

import cv2
from torchvision import transforms

FRAME_TF = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.48145466, 0.4578275, 0.40821073],
                         [0.26862954, 0.26130258, 0.27577711]),
])

def sample_frames(vpath, n=N_FRAMES):
    if USE_DECORD:
        try:
            vr  = VideoReader(vpath, ctx=dcpu(0))
            idx = np.linspace(0, len(vr)-1, n, dtype=int)
            return torch.stack([FRAME_TF(f) for f in vr.get_batch(idx).asnumpy()])
        except Exception:
            pass
    cap = cv2.VideoCapture(vpath)
    tot = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    idx = np.linspace(0, tot-1, n, dtype=int)
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ret, f = cap.read()
        if not ret: f = np.zeros((224,224,3), dtype=np.uint8)
        out.append(FRAME_TF(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
    cap.release()
    return torch.stack(out)


class BilingualDataset(Dataset):
    def __init__(self, df, video_dir, lang="both", n=N_FRAMES):
        self.vdir = video_dir; self.n = n; self._cache = {}
        rows = []
        for _, r in df.iterrows():
            if lang in ("en", "both"):
                rows.append({"text": str(r["caption_en"]), "video": str(r["video_filename"])})
            if lang in ("ne", "both") and pd.notna(r.get("caption_ne")):
                rows.append({"text": str(r["caption_ne"]), "video": str(r["video_filename"])})
        self.data = rows

    def __len__(self): return len(self.data)

    def __getitem__(self, i):
        row = self.data[i]; vn = row["video"]
        if vn not in self._cache:
            vp = os.path.join(self.vdir, vn)
            self._cache[vn] = sample_frames(vp, self.n) if os.path.exists(vp) \
                              else torch.zeros(self.n, 3, 224, 224)
        return row["text"], self._cache[vn], vn


def collate(batch):
    return [b[0] for b in batch], torch.stack([b[1] for b in batch]), [b[2] for b in batch]


def build_splits(csv_path, val_frac=0.15, seed=42):
    df = pd.read_csv(csv_path)
    en_col  = next(c for c in df.columns if any(k in c.lower() for k in ["english","caption_en","caption"]))
    ne_cols = [c for c in df.columns if any(k in c.lower() for k in ["nepali","caption_ne"])]
    vid_col = next(c for c in df.columns if "video" in c.lower() and "file" in c.lower())
    df = df.rename(columns={en_col: "caption_en", vid_col: "video_filename"})
    df["caption_ne"] = df[ne_cols[0]] if ne_cols else None
    vids  = sorted(df["video_filename"].unique())
    rng   = np.random.default_rng(seed)
    vids  = rng.permutation(vids)
    n_val = max(1, int(len(vids)*val_frac))
    val_v, train_v = set(vids[:n_val]), set(vids[n_val:])
    train_df = df[df["video_filename"].isin(train_v)].reset_index(drop=True)
    val_df   = df[df["video_filename"].isin(val_v)].reset_index(drop=True)
    print(f"Train: {len(train_df)} pairs / {len(train_v)} videos")
    print(f"Val  : {len(val_df)} pairs / {len(val_v)} videos")
    return train_df, val_df


train_df, val_df = build_splits(MASTER_CSV)
train_ds  = BilingualDataset(train_df, VIDEO_DIR, lang="both")
val_ds    = BilingualDataset(val_df,   VIDEO_DIR, lang="both")
train_ldr = DataLoader(train_ds, BATCH_SIZE, shuffle=True,  num_workers=4,
                       collate_fn=collate, pin_memory=True, persistent_workers=True)
val_ldr   = DataLoader(val_ds,   BATCH_SIZE, shuffle=False, num_workers=4,
                       collate_fn=collate, pin_memory=True, persistent_workers=True)
print(f"Loaders: train={len(train_ldr)} val={len(val_ldr)} batches")

# ── 8. Metrics ────────────────────────────────────────────────────────────────
def _eval_retrieval(q_embs, g_embs, q2g):
    sims = q_embs @ g_embs.T
    r1,r5,r10,medr,mrrs,ndcgs,maps,hits = [],[],[],[],[],[],[],[]
    for qi in range(q_embs.shape[0]):
        correct = q2g.get(qi, set())
        if not correct: continue
        ranked  = torch.argsort(sims[qi], descending=True).tolist()
        hits10  = [1 if r in correct else 0 for r in ranked[:10]]
        roc     = [i+1 for i,r in enumerate(ranked) if r in correct]
        r1.append(float(any(r in correct for r in ranked[:1])))
        r5.append(float(any(r in correct for r in ranked[:5])))
        r10.append(float(any(r in correct for r in ranked[:10])))
        hits.append(float(ranked[0] in correct))
        mrrs.append(1.0/roc[0] if roc else 0)
        medr.append(roc[0] if roc else len(ranked))
        prec = [sum(hits10[:k+1])/(k+1) if hits10[k] else 0 for k in range(10)]
        maps.append(np.mean([p for p,h in zip(prec,hits10) if h]) if any(hits10) else 0)
        dcg  = sum(hits10[k]/math.log2(k+2) for k in range(10))
        idcg = sum(1/math.log2(k+2) for k in range(min(len(correct),10)))
        ndcgs.append(dcg/idcg if idcg>0 else 0)
    return {"R@1": np.mean(r1), "R@5": np.mean(r5), "R@10": np.mean(r10),
            "MedR": np.median(medr), "MRR": np.mean(mrrs),
            "nDCG@10": np.mean(ndcgs), "MAP@10": np.mean(maps), "HITS@1": np.mean(hits)}


@torch.no_grad()
def evaluate(model, loader, label="val"):
    model.eval()
    all_tf, all_vf, all_vn = [], [], []
    for texts, frames, vnames in tqdm(loader, desc=f"Embed {label}", leave=False):
        all_tf.append(model.encode_text(texts, mclip_tokenizer).cpu())
        all_vf.append(model.encode_video(frames).cpu())
        all_vn.extend(vnames)
    text_embs  = torch.cat(all_tf)
    video_embs = torch.cat(all_vf)
    uniq_v = list(dict.fromkeys(all_vn))
    v2gi   = {v:i for i,v in enumerate(uniq_v)}
    vn2idx = {}
    for i,v in enumerate(all_vn): vn2idx.setdefault(v, set()).add(i)
    g_vid = torch.zeros(len(uniq_v), text_embs.shape[1])
    cnts  = torch.zeros(len(uniq_v))
    for i,v in enumerate(all_vn):
        g_vid[v2gi[v]] += video_embs[i]; cnts[v2gi[v]] += 1
    g_vid = F.normalize(g_vid / cnts.unsqueeze(1), dim=-1)
    q2g_t2v = {i: {v2gi[all_vn[i]]} for i in range(len(all_vn))}
    q2g_v2t = {v2gi[v]: vn2idx[v] for v in uniq_v}
    return {"T2V": _eval_retrieval(text_embs, g_vid, q2g_t2v),
            "V2T": _eval_retrieval(g_vid, text_embs, q2g_v2t)}


def print_results(res, prefix=""):
    for direction, m in res.items():
        print(f"{prefix}[{direction}] "
              f"R@1={m['R@1']:.4f} R@5={m['R@5']:.4f} R@10={m['R@10']:.4f} "
              f"MedR={m['MedR']:.1f} MRR={m['MRR']:.4f} "
              f"nDCG={m['nDCG@10']:.4f} MAP={m['MAP@10']:.4f}")

# ── 9. Loss, checkpoints, scheduler ─────────────────────────────────────────
def infonce(s_t2v, s_v2t):
    N = s_t2v.shape[0]
    lbl = torch.arange(N, device=DEVICE)
    return (F.cross_entropy(s_t2v, lbl) + F.cross_entropy(s_v2t, lbl)) / 2


def save_ckpt(model, opt, sched, ep, res, best, tag):
    obj = {"epoch": ep, "model": model.state_dict(), "optimizer": opt.state_dict(),
           "scheduler": sched.state_dict() if sched else None, "results": res}
    p = f"{OUTPUT_DIR}/checkpoints/{tag}_e{ep:02d}.pt"
    torch.save(obj, p)
    if best: shutil.copy(p, f"{OUTPUT_DIR}/checkpoints/{tag}_best.pt")
    return p


def load_ckpt(model, opt, sched, tag):
    ckpts = sorted(glob.glob(f"{OUTPUT_DIR}/checkpoints/{tag}_e*.pt"))
    if not ckpts: return 0
    obj = torch.load(ckpts[-1], map_location=DEVICE, weights_only=False)
    model.load_state_dict(obj["model"])
    try: opt.load_state_dict(obj["optimizer"])
    except: pass
    if sched and obj.get("scheduler"):
        try: sched.load_state_dict(obj["scheduler"])
        except: pass
    print(f"Resumed from epoch {obj['epoch']}")
    return obj["epoch"] + 1


def make_scheduler(opt, n_epochs, warmup):
    total = n_epochs * len(train_ldr) // GRAD_ACCUM
    warm  = warmup   * len(train_ldr) // GRAD_ACCUM
    def lr_fn(step):
        if step < warm: return step / max(1, warm)
        prog = (step-warm) / max(1, total-warm)
        return 0.5*(1+math.cos(math.pi*prog))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)


def train_epoch(model, loader, opt, scaler, sched, epoch):
    model.train(); total = 0.0; opt.zero_grad()
    bar = tqdm(enumerate(loader), total=len(loader), desc=f"E{epoch}", leave=False)
    for step, (texts, frames, _) in bar:
        frames = frames.to(DEVICE)
        with torch.amp.autocast("cuda"):
            s_t2v, s_v2t = model(texts, frames, mclip_tokenizer, use_prompts=True)
            loss = infonce(s_t2v, s_v2t) / GRAD_ACCUM
        scaler.scale(loss).backward()
        if (step+1) % GRAD_ACCUM == 0 or step+1 == len(loader):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad()
            if sched: sched.step()
        total += loss.item() * GRAD_ACCUM
        bar.set_postfix({"loss": f"{total/(step+1):.4f}"})
    return total / len(loader)

# ── 10. Phase control ─────────────────────────────────────────────────────────
def set_phase(model, phase):
    if phase == 1:
        for p in model.visual.parameters(): p.requires_grad = False
        for p in model.mclip.transformer.parameters(): p.requires_grad = False
        for m in [model.mclip.LinearTransformation, model.cross_fa,
                  model.vsp, model.pool, model.vid_proj]:
            m.requires_grad_(True)
        model.scale.requires_grad = True
    else:
        for p in model.parameters(): p.requires_grad = True
    n_tr  = sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6
    n_tot = sum(p.numel() for p in model.parameters())/1e6
    print(f"Phase {phase}: {n_tr:.1f}M / {n_tot:.1f}M trainable")


def make_opt(model, phase):
    if phase == 1:
        return torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    head_keys = ["LinearTransformation","cross_fa","vsp","pool","vid_proj","scale"]
    hp, ep = [], []
    for n,p in model.named_parameters():
        if not p.requires_grad: continue
        if any(k in n for k in head_keys): hp.append(p)
        else: ep.append(p)
    return torch.optim.AdamW(
        [{"params": ep, "lr": LR_ENCODER},
         {"params": hp, "lr": LR_HEAD_P2}],
        weight_decay=WEIGHT_DECAY)

# ── 11. MAIN TRAINING ─────────────────────────────────────────────────────────
print("=" * 60)
print("X-CLIP v2 + M-CLIP  |  CrossFrameAttn + VideoPrompts  |  GPU 1")
print("=" * 60)

scaler   = torch.amp.GradScaler("cuda")
all_rows = []
best_r1  = 0.0
log_csv  = f"{OUTPUT_DIR}/train_log.csv"

# Phase 1
set_phase(model, 1)
opt1   = make_opt(model, 1)
sched1 = make_scheduler(opt1, EPOCHS_PHASE1, WARMUP_EPOCHS)
ep0    = load_ckpt(model, opt1, sched1, "xclip_v2_p1")

for ep in range(ep0, EPOCHS_PHASE1):
    t0   = time.time()
    loss = train_epoch(model, train_ldr, opt1, scaler, sched1, ep)
    res  = evaluate(model, val_ldr)
    r1   = res["T2V"]["R@1"]
    best = r1 > best_r1; best_r1 = max(best_r1, r1)
    row  = {"ep":ep,"phase":1,"loss":loss,"s":int(time.time()-t0),
            **{f"T2V_{k}":v for k,v in res["T2V"].items()},
            **{f"V2T_{k}":v for k,v in res["V2T"].items()}}
    all_rows.append(row); pd.DataFrame(all_rows).to_csv(log_csv, index=False)
    save_ckpt(model, opt1, sched1, ep, res, best, "xclip_v2_p1")
    print(f"[P1 ep{ep:02d}] loss={loss:.4f}  {'★' if best else ' '}")
    print_results(res, prefix="  ")

# Phase 2
set_phase(model, 2)
opt2   = make_opt(model, 2)
sched2 = make_scheduler(opt2, EPOCHS_PHASE2, 1)
ep0    = load_ckpt(model, opt2, sched2, "xclip_v2_p2")
ep0    = max(ep0, EPOCHS_PHASE1)

for ep in range(ep0, TOTAL_EPOCHS):
    t0   = time.time()
    loss = train_epoch(model, train_ldr, opt2, scaler, sched2, ep)
    res  = evaluate(model, val_ldr)
    r1   = res["T2V"]["R@1"]
    best = r1 > best_r1; best_r1 = max(best_r1, r1)
    row  = {"ep":ep,"phase":2,"loss":loss,"s":int(time.time()-t0),
            **{f"T2V_{k}":v for k,v in res["T2V"].items()},
            **{f"V2T_{k}":v for k,v in res["V2T"].items()}}
    all_rows.append(row); pd.DataFrame(all_rows).to_csv(log_csv, index=False)
    save_ckpt(model, opt2, sched2, ep, res, best, "xclip_v2_p2")
    print(f"[P2 ep{ep:02d}] loss={loss:.4f}  {'★' if best else ' '}")
    print_results(res, prefix="  ")

print(f"\nTraining done!  Best T2V R@1={best_r1:.4f} ({100*best_r1:.2f}%)")

# ── 12. Final evaluation ─────────────────────────────────────────────────────
best_p = f"{OUTPUT_DIR}/checkpoints/xclip_v2_p2_best.pt"
if not os.path.exists(best_p):
    best_p = f"{OUTPUT_DIR}/checkpoints/xclip_v2_p1_best.pt"

if os.path.exists(best_p):
    ckpt = torch.load(best_p, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"\nLoaded best checkpoint from epoch {ckpt['epoch']}")

final_rows = []
for lang in ["en", "ne", "both"]:
    ds  = BilingualDataset(val_df, VIDEO_DIR, lang=lang)
    ldr = DataLoader(ds, BATCH_SIZE, shuffle=False, num_workers=4, collate_fn=collate)
    if len(ldr) == 0: continue
    res = evaluate(model, ldr, label=lang)
    print(f"\n── {lang.upper()} ──")
    print_results(res)
    for direction, metrics in res.items():
        final_rows.append({"model":"XCLIP+MCLIP_v2","lang":lang,
                           "direction":direction, **metrics})

final_df = pd.DataFrame(final_rows)
final_df.to_csv(f"{OUTPUT_DIR}/final_results.csv", index=False)
print(f"\nResults saved: {OUTPUT_DIR}/final_results.csv")
print(final_df.to_string(index=False))

# ── 13. HuggingFace upload ────────────────────────────────────────────────────
try:
    from huggingface_hub import HfApi, create_repo
    api = HfApi(token=HF_TOKEN)
    user_info = api.whoami()
    username  = user_info["name"]
    repo_id   = f"{username}/{HF_REPO_NAME}"

    print(f"\nUploading to HuggingFace: {repo_id}")
    create_repo(repo_id, token=HF_TOKEN, exist_ok=True, private=False, repo_type="model")

    card = f"""---
language:
  - ne
  - en
tags:
  - video-text-retrieval
  - multilingual
  - xclip
  - mclip
  - nepali
  - bilingual
---

# X-CLIP + M-CLIP: Bilingual Nepali-English Video-Text Retrieval

Fine-tuned on a bilingual Nepali-English video dataset (4,246 pairs, 750 videos).

## Architecture
- **Visual**: CLIP ViT-B/32 + Cross-Frame Attention (4-layer Transformer) + Video-Specific Prompts
- **Text**: M-CLIP (XLM-Roberta-Large-Vit-B-32) — supports Nepali and English
- **Training**: 2-phase (frozen → full fine-tuning), InfoNCE loss, cosine LR schedule

## Results (val set)
{final_df[final_df['lang']=='both'].to_markdown(index=False)}
"""
    with open(f"{OUTPUT_DIR}/README.md", "w") as f: f.write(card)

    for local, remote in [
        (best_p,                          "model_best.pt"),
        (f"{OUTPUT_DIR}/final_results.csv", "final_results.csv"),
        (f"{OUTPUT_DIR}/train_log.csv",     "train_log.csv"),
        (f"{OUTPUT_DIR}/README.md",         "README.md"),
    ]:
        if os.path.exists(local):
            api.upload_file(path_or_fileobj=local, path_in_repo=remote,
                            repo_id=repo_id, token=HF_TOKEN)

    print(f"Uploaded to: https://huggingface.co/{repo_id}")

except Exception as e:
    print(f"HF upload failed: {e}")
