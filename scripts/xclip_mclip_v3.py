"""
xclip_mclip_v3.py
X-CLIP + M-CLIP v3 — CrossFrameAttn + VideoPrompts, mmap zero-leak cache, VRAM-safe Phase 2
Run: CUDA_VISIBLE_DEVICES=1 python xclip_mclip_v3.py 2>&1 | tee xclip_v3.log
"""
import os, sys, json, time, glob, shutil, math, warnings, gc
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

print(f"PyTorch: {torch.__version__}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

# ── Paths ─────────────────────────────────────────────────────────────────────
MASTER_CSV       = "/home/sure/avs/hf_data/master_dataset.csv"
VIDEO_DIR        = "/home/sure/avs/hf_data/unique_videos"
FRAME_CACHE_FILE = "/home/sure/avs/hf_data/frames_cache_8x224.pt"
OUTPUT_DIR       = "/home/sure/avs/outputs/xclip_mclip_v3"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/checkpoints", exist_ok=True)
print(f"MASTER_CSV: {MASTER_CSV} -- {os.path.exists(MASTER_CSV)}")
print(f"VIDEO_DIR : {VIDEO_DIR}  -- {os.path.exists(VIDEO_DIR)}")
print(f"CACHE_FILE: {FRAME_CACHE_FILE} -- exists: {os.path.exists(FRAME_CACHE_FILE)}")

# ── Hyperparameters ───────────────────────────────────────────────────────────
DEVICE  = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
vram_gb = torch.cuda.get_device_properties(0).total_memory/1e9 if torch.cuda.is_available() else 0

# Phase 1: micro-batch 8, grad accum 4 = 32 effective batch
BATCH_SIZE_P1 = 8 if vram_gb >= 10 else 4
GRAD_ACCUM_P1 = 4
# Phase 2: micro-batch 4, grad accum 8 = 32 effective batch (cuts activation memory in half!)
BATCH_SIZE_P2 = 4
GRAD_ACCUM_P2 = 8
EFF_BATCH     = 32

N_FRAMES      = 8
EMBED_DIM     = 512
LR_HEAD       = 3e-4
LR_ENCODER    = 5e-6
LR_HEAD_P2    = 1e-4

EPOCHS_PHASE1 = 100  # Let Phase 1 train to full convergence
EPOCHS_PHASE2 = 150  # Up to 150 epochs of full fine-tuning
TOTAL_EPOCHS  = EPOCHS_PHASE1 + EPOCHS_PHASE2

WEIGHT_DECAY    = 0.01
LABEL_SMOOTHING = 0.1
ES_PATIENCE     = 20
ES_MIN_DELTA    = 0.0005
WARMUP_EPOCHS   = 3
T_0             = 20
T_MULT          = 2
TOP_K_CKPTS     = 3
SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
HF_TOKEN = os.environ.get("HF_TOKEN", "") or os.environ.get("HUGGING_FACE_HUB_TOKEN", "")
HF_REPO_NAME = "xclip-mclip-bilingual-nepali-english"
# HF_TOKEN must be set via environment variable: export HF_TOKEN=hf_xxx

print(f"EFF_BATCH={EFF_BATCH}, Phase 1 max={EPOCHS_PHASE1}, Phase 2 max={EPOCHS_PHASE2}")
print(f"Early stopping: patience={ES_PATIENCE}, min_delta={ES_MIN_DELTA}")

# ── Dependencies ──────────────────────────────────────────────────────────────
import subprocess
def pip(*pkgs): subprocess.run([sys.executable,"-m","pip","install","-q",*pkgs], check=True)
pip("multilingual-clip","transformers>=4.20","opencv-python-headless","decord","ftfy","regex","einops","huggingface_hub")
pip("git+https://github.com/openai/CLIP.git")
print("Deps installed.")

# ── M-CLIP ────────────────────────────────────────────────────────────────────
from transformers import XLMRobertaModel, AutoTokenizer
from huggingface_hub import hf_hub_download

MCLIP_REPO = "M-CLIP/XLM-Roberta-Large-Vit-B-32"

class MCLIPWrapper(nn.Module):
    def __init__(self, backbone, in_dim=1024, out_dim=512):
        super().__init__()
        self.transformer = backbone
        self.LinearTransformation = nn.Linear(in_dim, out_dim)
    def forward(self, texts, tokenizer, device=None):
        if device is None: device = next(self.parameters()).device
        enc = tokenizer(texts, return_tensors="pt", padding=True,
                        truncation=True, max_length=77).to(device)
        out = self.transformer(**enc)
        return self.LinearTransformation(out.last_hidden_state[:, 0, :])

print("Loading XLM-Roberta-Large (M-CLIP backbone)...")
_backbone       = XLMRobertaModel.from_pretrained("xlm-roberta-large")
mclip_tokenizer = AutoTokenizer.from_pretrained(MCLIP_REPO)
mclip_model     = MCLIPWrapper(_backbone, 1024, 512)
_wpath = hf_hub_download(MCLIP_REPO, "pytorch_model.bin")
_st    = torch.load(_wpath, map_location="cpu", weights_only=False)
_lin   = {k.replace("LinearTransformation.", ""): v for k, v in _st.items() if "LinearTransformation" in k}
mclip_model.LinearTransformation.load_state_dict(_lin)
mclip_model = mclip_model.to(DEVICE)
with torch.no_grad():
    _e = mclip_model.forward(["A dog playing","एउटा कुकुर खेल्दैछ"], mclip_tokenizer)
print(f"M-CLIP ready. Shape={_e.shape}  EN/NE sim={F.cosine_similarity(_e[0:1],_e[1:2]).item():.4f}")

# ── Visual encoder: CLIP ViT-B/32 ─────────────────────────────────────────────
import clip as openai_clip
print("Loading CLIP ViT-B/32 visual encoder...")
clip_model, _  = openai_clip.load("ViT-B/32", device=DEVICE, jit=False)
visual_encoder = clip_model.visual.float()

# ── Normalization constants (GPU accelerated, zero memory leak) ───────────────
NORM_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEVICE).view(1, 1, 3, 1, 1)
NORM_STD  = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEVICE).view(1, 1, 3, 1, 1)

# ── X-CLIP Components ─────────────────────────────────────────────────────────
class CrossFrameAttn(nn.Module):
    def __init__(self, dim=512, n_heads=8, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
    def forward(self, x):
        out, _ = self.attn(x, x, x)
        return self.norm(x + out)

class VideoSpecificPrompts(nn.Module):
    def __init__(self, dim=512, n_prompts=8, dropout=0.1):
        super().__init__()
        self.n   = n_prompts
        self.gen = nn.Sequential(nn.Linear(dim, dim*2), nn.GELU(), nn.Linear(dim*2, dim*n_prompts))
        self.attn= nn.MultiheadAttention(dim, 8, dropout=dropout, batch_first=True)
        self.norm= nn.LayerNorm(dim)
    def forward(self, vf, tf):
        B, T, D = vf.shape
        prompts = self.gen(tf).view(B, self.n, D)
        out, _  = self.attn(vf, prompts, prompts)
        return self.norm(vf + out)

class LearnedPool(nn.Module):
    def __init__(self, dim=512, dropout=0.1):
        super().__init__()
        self.q    = nn.Parameter(torch.randn(1,1,dim)*0.02)
        self.attn = nn.MultiheadAttention(dim, 8, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
    def forward(self, x):
        q = self.q.expand(x.shape[0], -1, -1)
        out, _ = self.attn(q, x, x)
        return self.norm(out.squeeze(1))

class XCLIPMCLIPv3(nn.Module):
    def __init__(self, visual, mclip, embed_dim=512, temp=0.07):
        super().__init__()
        self.visual   = visual
        self.mclip    = mclip
        self.cross_fa = CrossFrameAttn(embed_dim)
        self.vsp      = VideoSpecificPrompts(embed_dim)
        self.pool     = LearnedPool(embed_dim)
        self.vid_proj = nn.Sequential(nn.Linear(embed_dim,embed_dim), nn.GELU(),
                                      nn.Dropout(0.1), nn.Linear(embed_dim,embed_dim))
        self.scale    = nn.Parameter(torch.ones([]) * math.log(1/temp))

    def encode_text(self, texts, tok):
        f = self.mclip.forward(texts, tok, device=DEVICE).float()
        return F.normalize(f, dim=-1)

    def _extract_frames(self, frames):
        if frames.dtype == torch.uint8:
            frames = (frames.to(DEVICE, non_blocking=True).float().div_(255.0) - NORM_MEAN) / NORM_STD
        B, T, C, H, W = frames.shape
        f = frames.view(B*T, C, H, W).to(DEVICE)
        with torch.amp.autocast("cuda"):
            feats = self.visual(f.half()).float()
        return feats.view(B, T, -1)

    def encode_video(self, frames):
        vf = self._extract_frames(frames)
        vf = self.cross_fa(vf)
        vf = self.pool(vf)
        return F.normalize(self.vid_proj(vf), dim=-1)

    def encode_video_conditioned(self, frames, tf):
        vf = self._extract_frames(frames)
        vf = self.vsp(vf, tf)
        vf = self.cross_fa(vf)
        vf = self.pool(vf)
        return F.normalize(self.vid_proj(vf), dim=-1)

    def logits(self, tf, vf):
        s = self.scale.exp().clamp(max=100)
        return s*(tf@vf.T), s*(vf@tf.T)

    def forward(self, texts, frames, tok):
        tf = self.encode_text(texts, tok)
        vf = self.encode_video_conditioned(frames, tf)
        return self.logits(tf, vf)

model = XCLIPMCLIPv3(visual_encoder, mclip_model, EMBED_DIM).to(DEVICE)
n_p   = sum(p.numel() for p in model.parameters())/1e6
print(f"X-CLIP+MCLIP v3: {n_p:.1f}M params")
if torch.cuda.is_available():
    print(f"VRAM used: {torch.cuda.memory_allocated(DEVICE)/1e9:.2f} GB")

# ── Frame Cache (Zero-leak mmap shared across workers and processes) ──────────
def load_or_build_frame_cache(video_dir, cache_path, n_frames=N_FRAMES):
    if os.path.exists(cache_path):
        print(f"Loading cached frames from {cache_path} (mmap=True)...")
        return torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)
    
    print(f"Frame cache not found at {cache_path}. Building now (one-time, ~3-5 mins)...")
    vfiles = sorted(glob.glob(os.path.join(video_dir, "*.mp4")))
    if not vfiles:
        raise FileNotFoundError(f"No mp4 videos found in {video_dir}")
    
    import cv2
    try:
        from decord import VideoReader, cpu as dcpu
        has_decord = True
    except ImportError:
        has_decord = False

    cache = {}
    for vp in tqdm(vfiles, desc="Pre-extracting video frames"):
        vn = os.path.basename(vp)
        frames = []
        if has_decord:
            try:
                vr = VideoReader(vp, ctx=dcpu(0))
                idx = np.linspace(0, len(vr) - 1, n_frames, dtype=int)
                for f in vr.get_batch(idx).asnumpy():
                    frames.append(cv2.resize(f, (224, 224)))
            except Exception:
                frames = []
        if not frames:
            cap = cv2.VideoCapture(vp)
            tot = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            idx = np.linspace(0, tot - 1, n_frames, dtype=int)
            for i in idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ret, f = cap.read()
                if not ret: f = np.zeros((224, 224, 3), dtype=np.uint8)
                else: f = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (224, 224))
                frames.append(f)
            cap.release()
        cache[vn] = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous() # uint8 (8, 3, 224, 224)

    tmp_p = cache_path + f".tmp_{os.getpid()}"
    torch.save(cache, tmp_p)
    if not os.path.exists(cache_path):
        os.replace(tmp_p, cache_path)
    else:
        try: os.remove(tmp_p)
        except: pass
    print(f"Saved frame cache: {cache_path} ({os.path.getsize(cache_path)/1e6:.1f} MB)")
    return torch.load(cache_path, map_location="cpu", weights_only=False, mmap=True)

class BilingualDataset(Dataset):
    def __init__(self, df, frames_cache, lang="both"):
        self.frames = frames_cache
        rows = []
        for _, r in df.iterrows():
            if lang in ("en","both"): rows.append({"text":str(r["caption_en"]),"video":str(r["video_filename"])})
            if lang in ("ne","both") and pd.notna(r.get("caption_ne")): rows.append({"text":str(r["caption_ne"]),"video":str(r["video_filename"])})
        self.data = rows
    def __len__(self): return len(self.data)
    def __getitem__(self, i):
        row = self.data[i]; vn = row["video"]
        f = self.frames.get(vn)
        if f is None:
            f = torch.zeros((N_FRAMES, 3, 224, 224), dtype=torch.uint8)
        return row["text"], f, vn

def collate(batch): return [b[0] for b in batch], torch.stack([b[1] for b in batch]), [b[2] for b in batch]

def build_splits(csv, val_frac=0.15, seed=42):
    df = pd.read_csv(csv)
    en_col  = next(c for c in df.columns if any(k in c.lower() for k in ["english","caption_en","caption"]))
    ne_cols = [c for c in df.columns if any(k in c.lower() for k in ["nepali","caption_ne"])]
    vid_col = next(c for c in df.columns if "video" in c.lower() and "file" in c.lower())
    df = df.rename(columns={en_col:"caption_en", vid_col:"video_filename"})
    df["caption_ne"] = df[ne_cols[0]] if ne_cols else None
    vids  = sorted(df["video_filename"].unique())
    rng   = np.random.default_rng(seed); vids = rng.permutation(vids)
    n_val = max(1, int(len(vids)*val_frac))
    val_v, train_v = set(vids[:n_val]), set(vids[n_val:])
    tdf = df[df["video_filename"].isin(train_v)].reset_index(drop=True)
    vdf = df[df["video_filename"].isin(val_v)].reset_index(drop=True)
    print(f"Train: {len(tdf)} pairs / {len(train_v)} videos")
    print(f"Val  : {len(vdf)} pairs / {len(val_v)} videos")
    return tdf, vdf

frames_cache = load_or_build_frame_cache(VIDEO_DIR, FRAME_CACHE_FILE, N_FRAMES)
train_df, val_df = build_splits(MASTER_CSV)
train_ds  = BilingualDataset(train_df, frames_cache, lang="both")
val_ds    = BilingualDataset(val_df,   frames_cache, lang="both")

# Dataloaders:
train_ldr_p1 = DataLoader(train_ds, BATCH_SIZE_P1, shuffle=True,  num_workers=2, collate_fn=collate, pin_memory=True)
train_ldr_p2 = DataLoader(train_ds, BATCH_SIZE_P2, shuffle=True,  num_workers=2, collate_fn=collate, pin_memory=True)
val_ldr      = DataLoader(val_ds,   BATCH_SIZE_P1, shuffle=False, num_workers=0, collate_fn=collate)
print(f"Loaders: P1_train={len(train_ldr_p1)}, P2_train={len(train_ldr_p2)}, val={len(val_ldr)} batches")

# ── Metrics (Cosine similarity of normalized vectors) ─────────────────────────
def _eval_retrieval(q, g, q2g):
    sims = q @ g.T
    r1,r5,r10,medr,mrrs,ndcgs,maps,hits = [],[],[],[],[],[],[],[]
    for qi in range(q.shape[0]):
        correct = q2g.get(qi, set())
        if not correct: continue
        ranked = torch.argsort(sims[qi], descending=True).tolist()
        h10    = [1 if r in correct else 0 for r in ranked[:10]]
        roc    = [i+1 for i,r in enumerate(ranked) if r in correct]
        r1.append(float(any(r in correct for r in ranked[:1])))
        r5.append(float(any(r in correct for r in ranked[:5])))
        r10.append(float(any(r in correct for r in ranked[:10])))
        hits.append(float(ranked[0] in correct))
        mrrs.append(1.0/roc[0] if roc else 0)
        medr.append(roc[0] if roc else len(ranked))
        prec = [sum(h10[:k+1])/(k+1) if h10[k] else 0 for k in range(10)]
        maps.append(np.mean([p for p,h in zip(prec,h10) if h]) if any(h10) else 0)
        dcg  = sum(h10[k]/math.log2(k+2) for k in range(10))
        idcg = sum(1/math.log2(k+2) for k in range(min(len(correct),10)))
        ndcgs.append(dcg/idcg if idcg > 0 else 0)
    return {"R@1":np.mean(r1),"R@5":np.mean(r5),"R@10":np.mean(r10),
            "MedR":np.median(medr),"MRR":np.mean(mrrs),
            "nDCG@10":np.mean(ndcgs),"MAP@10":np.mean(maps),"HITS@1":np.mean(hits)}

@torch.no_grad()
def evaluate(model, loader, label="val"):
    model.eval()
    all_tf, all_vf, all_vn = [], [], []
    for texts, frames, vnames in tqdm(loader, desc=f"Embed {label}", leave=False):
        all_tf.append(model.encode_text(texts, mclip_tokenizer).cpu())
        all_vf.append(model.encode_video(frames).cpu())
        all_vn.extend(vnames)
    te = torch.cat(all_tf); ve = torch.cat(all_vf)
    uniq_v = list(dict.fromkeys(all_vn)); v2gi = {v:i for i,v in enumerate(uniq_v)}
    vn2idx = {}
    for i,v in enumerate(all_vn): vn2idx.setdefault(v, set()).add(i)
    g = torch.zeros(len(uniq_v), te.shape[1]); cnt = torch.zeros(len(uniq_v))
    for i,v in enumerate(all_vn): g[v2gi[v]] += ve[i]; cnt[v2gi[v]] += 1
    g = F.normalize(g / cnt.unsqueeze(1), dim=-1)
    q2g_t2v = {i: {v2gi[all_vn[i]]} for i in range(len(all_vn))}
    q2g_v2t = {v2gi[v]: vn2idx[v] for v in uniq_v}
    gc.collect()
    return {"T2V": _eval_retrieval(te, g, q2g_t2v), "V2T": _eval_retrieval(g, te, q2g_v2t)}

def print_results(res, pfx=""):
    for d, m in res.items():
        print(f"{pfx}[{d}] R@1={m['R@1']:.4f} R@5={m['R@5']:.4f} R@10={m['R@10']:.4f} "
              f"MedR={m['MedR']:.1f} MRR={m['MRR']:.4f} nDCG={m['nDCG@10']:.4f} MAP={m['MAP@10']:.4f}")

# ── Loss ──────────────────────────────────────────────────────────────────────
def infonce(s_t2v, s_v2t):
    N   = s_t2v.shape[0]
    lbl = torch.arange(N, device=DEVICE)
    smooth = torch.full_like(s_t2v, LABEL_SMOOTHING/(N-1))
    smooth.scatter_(1, lbl.unsqueeze(1), 1.0-LABEL_SMOOTHING)
    l1 = -(smooth * F.log_softmax(s_t2v, dim=-1)).sum(-1).mean()
    l2 = -(smooth * F.log_softmax(s_v2t, dim=-1)).sum(-1).mean()
    return (l1+l2)/2

# ── Early stopping ─────────────────────────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience=ES_PATIENCE, min_delta=ES_MIN_DELTA):
        self.patience = patience; self.min_delta = min_delta
        self.best = -1.0; self.wait = 0
    def step(self, r1):
        if r1 > self.best + self.min_delta:
            self.best = r1; self.wait = 0; return False
        self.wait += 1
        return self.wait >= self.patience
    def status(self): return f"ES(best={self.best:.4f},wait={self.wait}/{self.patience})"

# ── Checkpoints ────────────────────────────────────────────────────────────────
top_k_p1, top_k_p2 = [], []

def save_ckpt(model, opt, sched, ep, res, is_best, tag, top_k):
    obj = {"epoch":ep,"model":model.state_dict(),"optimizer":opt.state_dict(),
           "scheduler":sched.state_dict() if sched else None,"results":res}
    p = f"{OUTPUT_DIR}/checkpoints/{tag}_e{ep:03d}.pt"
    torch.save(obj, p)
    if is_best: shutil.copy(p, f"{OUTPUT_DIR}/checkpoints/{tag}_best.pt")
    r1 = res["T2V"]["R@1"]
    top_k.append((r1, p)); top_k.sort(key=lambda x: x[0], reverse=True)
    while len(top_k) > TOP_K_CKPTS:
        _, old = top_k.pop()
        if os.path.exists(old) and "_best" not in old:
            try: os.remove(old)
            except: pass
    return p

def load_ckpt(model, opt, sched, tag):
    ckpts = sorted(glob.glob(f"{OUTPUT_DIR}/checkpoints/{tag}_e*.pt"))
    if not ckpts: return 0
    obj = torch.load(ckpts[-1], map_location="cpu", weights_only=False)
    model.load_state_dict(obj["model"], strict=False)
    if opt and "optimizer" in obj and obj["optimizer"]:
        try:
            opt_state = obj["optimizer"]
            valid = True
            all_params = [p for p in model.parameters() if p.requires_grad]
            for p_id, p in enumerate(all_params):
                if p_id in opt_state.get("state", {}):
                    p_state = opt_state["state"][p_id]
                    if "exp_avg" in p_state and p_state["exp_avg"].shape != p.shape:
                        valid = False
                        break
            if valid:
                opt.load_state_dict(opt_state)
                print("Optimizer state loaded successfully.")
            else:
                print("Notice: Optimizer state parameter ordering differs; using fresh optimizer (model weights are 100% intact).")
        except Exception as e:
            print(f"Notice: Using fresh optimizer ({e}).")
    if sched and obj.get("scheduler"):
        try: sched.load_state_dict(obj["scheduler"])
        except: pass
    ep_num = obj["epoch"] + 1
    print(f"Resumed from checkpoint: {ckpts[-1]} (ep{obj['epoch']})")
    del obj
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return ep_num

# ── Scheduler: warmup + CosineAnnealingWarmRestarts ──────────────────────────
def make_scheduler(opt, n_epochs, loader, accum):
    warmup_steps = WARMUP_EPOCHS * len(loader) // accum
    T0_steps     = T_0 * len(loader) // accum
    warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.05, end_factor=1.0, total_iters=warmup_steps)
    cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=T0_steps, T_mult=T_MULT, eta_min=1e-7)
    return torch.optim.lr_scheduler.SequentialLR(opt, schedulers=[warmup, cosine], milestones=[warmup_steps])

# ── Train one epoch ────────────────────────────────────────────────────────────
def train_epoch(model, loader, opt, scaler, sched, epoch, fwd_fn, accum):
    model.train(); total = 0.0; opt.zero_grad()
    bar = tqdm(enumerate(loader), total=len(loader), desc=f"E{epoch}", leave=False)
    for step, (texts, frames, _) in bar:
        with torch.amp.autocast("cuda"):
            s_t2v, s_v2t = fwd_fn(texts, frames)
            loss = infonce(s_t2v, s_v2t) / accum
        scaler.scale(loss).backward()
        if (step+1) % accum == 0 or step+1 == len(loader):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad()
            if sched: sched.step()
        total += loss.item() * accum
        bar.set_postfix({"loss": f"{total/(step+1):.4f}"})
    gc.collect()
    return total / len(loader)

# ── Phase control ─────────────────────────────────────────────────────────────
def set_phase(model, phase):
    if phase == 1:
        for p in model.visual.parameters(): p.requires_grad = False
        for p in model.mclip.transformer.parameters(): p.requires_grad = False
        for m in [model.mclip.LinearTransformation, model.cross_fa, model.vsp, model.pool, model.vid_proj]:
            m.requires_grad_(True)
        model.scale.requires_grad = True
    else:
        # Phase 2: Unfreeze visual encoder and top layers of XLM-R
        for p in model.visual.parameters(): p.requires_grad = True
        for m in [model.mclip.LinearTransformation, model.cross_fa, model.vsp, model.pool, model.vid_proj]:
            m.requires_grad_(True)
        model.scale.requires_grad = True
        
        # Keep 256M token embedding table frozen (saves 4.0 GB VRAM & prevents multilingual drift)
        for p in model.mclip.transformer.embeddings.parameters(): p.requires_grad = False
        
        # Freeze lower 18 transformer layers (preserves general multilingual representations)
        for layer in model.mclip.transformer.encoder.layer[:18]:
            for p in layer.parameters(): p.requires_grad = False
            
        # Fine-tune top 6 transformer layers (adapts to video caption retrieval)
        for layer in model.mclip.transformer.encoder.layer[18:]:
            for p in layer.parameters(): p.requires_grad = True
        
        # Enable gradient checkpointing on XLM-R (cuts transformer activation memory by ~70%)
        if hasattr(model.mclip.transformer, "gradient_checkpointing_enable"):
            model.mclip.transformer.gradient_checkpointing_enable()
            print("Gradient checkpointing enabled on M-CLIP transformer.")

    n_tr  = sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6
    n_tot = sum(p.numel() for p in model.parameters())/1e6
    print(f"Phase {phase}: {n_tr:.1f}M / {n_tot:.1f}M trainable")

def make_opt(model, phase):
    if phase == 1:
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=LR_HEAD, weight_decay=WEIGHT_DECAY, foreach=False)
    hp, ep = [], []
    head_names = ["LinearTransformation", "cross_fa", "vsp", "pool", "vid_proj", "scale"]
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        if any(k in n for k in head_names): hp.append(p)
        else: ep.append(p)
    # foreach=False avoids multi-tensor CUDA allocation spikes during step()
    return torch.optim.AdamW([{"params": ep, "lr": LR_ENCODER},
                              {"params": hp, "lr": LR_HEAD_P2}],
                             weight_decay=WEIGHT_DECAY, foreach=False)

fwd_fn = lambda texts, frames: model(texts, frames, mclip_tokenizer)

# ── MAIN TRAINING ─────────────────────────────────────────────────────────────
print("="*60)
print("X-CLIP v3 + M-CLIP  |  CrossFrameAttn + VideoPrompts  |  GPU 1")
print("="*60)

scaler   = torch.amp.GradScaler("cuda")
all_rows = []
best_r1  = 0.0
log_csv  = f"{OUTPUT_DIR}/train_log.csv"

# Restore previous training history if log exists
if os.path.exists(log_csv):
    try:
        prev_df = pd.read_csv(log_csv)
        all_rows = prev_df.to_dict(orient="records")
        if "T2V_R@1" in prev_df.columns and len(prev_df) > 0:
            best_r1 = float(prev_df["T2V_R@1"].max())
            print(f"Resumed history: {len(all_rows)} epochs logged, previous best T2V R@1={best_r1:.4f}")
    except Exception as e:
        print(f"Notice: could not read previous log_csv: {e}")

# ── Phase 1: Train heads until full convergence ───────────────────────────────
set_phase(model, 1)
opt1   = make_opt(model, 1)
sched1 = make_scheduler(opt1, EPOCHS_PHASE1, train_ldr_p1, GRAD_ACCUM_P1)
ep0    = load_ckpt(model, opt1, sched1, "xclip_v3_p1")
es     = EarlyStopping()
if best_r1 > 0:
    es.best = best_r1

last_p1_ep = ep0
for ep in range(ep0, EPOCHS_PHASE1):
    last_p1_ep = ep
    t0   = time.time()
    loss = train_epoch(model, train_ldr_p1, opt1, scaler, sched1, ep, fwd_fn, GRAD_ACCUM_P1)
    res  = evaluate(model, val_ldr)
    r1   = res["T2V"]["R@1"]
    best = r1 > best_r1; best_r1 = max(best_r1, r1)
    row  = {"ep":ep,"phase":1,"loss":loss,"s":int(time.time()-t0),
            **{f"T2V_{k}":v for k,v in res["T2V"].items()},
            **{f"V2T_{k}":v for k,v in res["V2T"].items()}}
    all_rows.append(row); pd.DataFrame(all_rows).to_csv(log_csv, index=False)
    save_ckpt(model, opt1, sched1, ep, res, best, "xclip_v3_p1", top_k_p1)
    stopped = es.step(r1)
    print(f"[P1 ep{ep:03d}] loss={loss:.4f}  {'* BEST' if best else '      '}  {es.status()}")
    print_results(res, pfx="  ")
    if stopped:
        print(f"Phase 1 early stopping at epoch {ep}. Best R@1={es.best:.4f}")
        break

# ── Phase 2: Full fine-tuning (VRAM-safe) ──────────────────────────────────────
print("")
print("="*60)
print("Transitioning to Phase 2: Full Fine-Tuning")
print("="*60)

# 1. Clean up Phase 1 memory completely (no duplicate optimizer states in VRAM!)
del opt1, sched1
gc.collect()
torch.cuda.empty_cache()

# 2. Load BEST Phase 1 checkpoint so Phase 2 starts from peak weights
best_p1 = f"{OUTPUT_DIR}/checkpoints/xclip_v3_p1_best.pt"
if os.path.exists(best_p1):
    ckpt = torch.load(best_p1, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded BEST Phase 1 checkpoint from epoch {ckpt['epoch']} (T2V R@1={ckpt['results']['T2V']['R@1']:.4f})")
    del ckpt
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

set_phase(model, 2)
opt2   = make_opt(model, 2)
sched2 = make_scheduler(opt2, EPOCHS_PHASE2, train_ldr_p2, GRAD_ACCUM_P2)

ep_p2  = load_ckpt(model, opt2, sched2, "xclip_v3_p2")
if ep_p2 == 0:
    ep_p2 = last_p1_ep + 1

es = EarlyStopping()
if best_r1 > 0:
    es.best = best_r1

for ep in range(ep_p2, TOTAL_EPOCHS):
    t0   = time.time()
    loss = train_epoch(model, train_ldr_p2, opt2, scaler, sched2, ep, fwd_fn, GRAD_ACCUM_P2)
    res  = evaluate(model, val_ldr)
    r1   = res["T2V"]["R@1"]
    best = r1 > best_r1; best_r1 = max(best_r1, r1)
    row  = {"ep":ep,"phase":2,"loss":loss,"s":int(time.time()-t0),
            **{f"T2V_{k}":v for k,v in res["T2V"].items()},
            **{f"V2T_{k}":v for k,v in res["V2T"].items()}}
    all_rows.append(row); pd.DataFrame(all_rows).to_csv(log_csv, index=False)
    save_ckpt(model, opt2, sched2, ep, res, best, "xclip_v3_p2", top_k_p2)
    stopped = es.step(r1)
    print(f"[P2 ep{ep:03d}] loss={loss:.4f}  {'* BEST' if best else '      '}  {es.status()}")
    print_results(res, pfx="  ")
    if stopped:
        print(f"Early stopping at epoch {ep} (phase 2). Best T2V R@1={es.best:.4f}")
        break

print(f"\nTraining done!  Best T2V R@1={best_r1:.4f} ({100*best_r1:.2f}%)")

# ── Final evaluation ──────────────────────────────────────────────────────────
best_p = f"{OUTPUT_DIR}/checkpoints/xclip_v3_p2_best.pt"
if not os.path.exists(best_p): best_p = f"{OUTPUT_DIR}/checkpoints/xclip_v3_p1_best.pt"
if os.path.exists(best_p):
    ckpt = torch.load(best_p, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"\nLoaded best checkpoint from epoch {ckpt['epoch']}")
    del ckpt
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

final_rows = []
for lang in ["en","ne","both"]:
    ds  = BilingualDataset(val_df, frames_cache, lang=lang)
    ldr = DataLoader(ds, BATCH_SIZE_P1, shuffle=False, num_workers=0, collate_fn=collate)
    if len(ldr) == 0: continue
    res = evaluate(model, ldr, label=lang)
    print(f"\n-- {lang.upper()} --"); print_results(res)
    for direction, metrics in res.items():
        final_rows.append({"model":"XCLIP+MCLIP_v3","lang":lang,"direction":direction,**metrics})

final_df = pd.DataFrame(final_rows)
final_df.to_csv(f"{OUTPUT_DIR}/final_results.csv", index=False)
print(f"\nSaved: {OUTPUT_DIR}/final_results.csv")
print(final_df.to_string(index=False))

# ── HuggingFace upload ────────────────────────────────────────────────────────
try:
    from huggingface_hub import HfApi, create_repo
    api      = HfApi(token=HF_TOKEN)
    username = api.whoami()["name"]
    repo_id  = f"{username}/{HF_REPO_NAME}"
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
---
# X-CLIP + M-CLIP v3: Bilingual Nepali-English Video-Text Retrieval

Fine-tuned on bilingual Nepali-English video dataset using Cross-Frame Attention and Video-Specific Prompts.

## Results
{final_df[final_df['lang']=='both'].to_markdown(index=False)}
"""
    with open(f"{OUTPUT_DIR}/README.md","w") as f: f.write(card)
    for local, remote in [
        (best_p,                            "model_best.pt"),
        (f"{OUTPUT_DIR}/final_results.csv", "final_results.csv"),
        (f"{OUTPUT_DIR}/train_log.csv",     "train_log.csv"),
        (f"{OUTPUT_DIR}/README.md",         "README.md"),
    ]:
        if os.path.exists(local):
            api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=repo_id, token=HF_TOKEN)
    print(f"Uploaded: https://huggingface.co/{repo_id}")
except Exception as e:
    print(f"HF upload failed: {e}")
