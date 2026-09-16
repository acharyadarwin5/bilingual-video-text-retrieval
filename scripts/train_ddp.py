#!/usr/bin/env python3
"""
train_ddp.py — CLIP4Clip bilingual finetune with DistributedDataParallel (2x 3080Ti)

Balanced VRAM (both GPUs hold optimizer), ~1.5x faster than DataParallel.
Uses local data at /home/sure/avs/hf_data (no re-download).

Run from conda env deepL:
  python train_ddp.py
  # or explicitly:
  torchrun --nproc_per_node=2 train_ddp.py

Outputs: ./outputs_clip4clip_3080ti/  -> best+last per config, streamed to HF repo
  ShivRamSaud/clip4clip-bilingual-retrieval (HF_TOKEN env or --hf_token)

Minimal: edit CONFIGS / MICRO_PER_GPU below if needed.
"""
import datetime
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import sys, json, time, glob, copy, warnings, math, shutil
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from tqdm.auto import tqdm

# --- HF token: env or paste here ---
HF_TOKEN = os.environ.get("HF_TOKEN","") or os.environ.get("HUGGING_FACE_HUB_TOKEN","")
# if you prefer to paste: HF_TOKEN = "hf_xxx"

from transformers import AutoTokenizer, AutoModel, CLIPProcessor, CLIPModel
from huggingface_hub import hf_hub_download, HfApi

# -------------------- config (edit here) --------------------
DATA_CANDIDATES = [
    "/home/sure/avs/hf_data",
    os.path.join(os.getcwd(), "hf_data"),
    os.path.join(os.getcwd(), "dataset"),
]
OUTPUT_DIR = os.path.join(os.getcwd(), "outputs_clip4clip_3080ti")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
N_FRAMES = 4  # 4 frames -> ~6.5GB peak (was 6 -> 10GB)
MICRO_PER_GPU = 2          # per-GPU micro batch (fits 12GB with XLM-R Large; eff kept via accum)
ACCUM_STEPS = 8            # effective = MICRO*2*ACCUM = 32 (quality preserved, peak quartered vs 8*2*2)
LR = 5e-5
EPOCHS_MEANP = 15
EPOCHS_OTHER = 12
ES_PATIENCE = 3
ES_MIN_EPOCHS = 5
ES_MIN_DELTA = 1e-4
NUM_WORKERS = 4
HF_REPO_ID = "ShivRamSaud/clip4clip-bilingual-retrieval"
MAKE_PUBLIC = True
KEEP_LOCAL_OUTPUTS = False  # False: stream to Hub and delete local .pt
CONFIGS = [
    ("meanP","bilingual",EPOCHS_MEANP),
    ("meanP","en_only",EPOCHS_MEANP),
    ("meanP","ne_only",EPOCHS_MEANP),
    ("seqTransf","bilingual",EPOCHS_OTHER),
    ("seqTransf","en_only",EPOCHS_OTHER),
    ("seqTransf","ne_only",EPOCHS_OTHER),
    ("tight","bilingual",EPOCHS_OTHER),
    ("tight","en_only",EPOCHS_OTHER),
    ("tight","ne_only",EPOCHS_OTHER),
]
CLIP_NAME = "openai/clip-vit-base-patch32"
MCLIP_NAME = "M-CLIP/XLM-Roberta-Large-Vit-B-32"
# ------------------------------------------------------------

def find_data():
    for base in DATA_CANDIDATES:
        # hf_data flat layout
        if os.path.isfile(os.path.join(base, "master_dataset.csv")) and os.path.isdir(os.path.join(base, "unique_videos")):
            return os.path.join(base, "master_dataset.csv"), os.path.join(base, "unique_videos")
        # dataset layout
        if os.path.isfile(os.path.join(base, "analysis_outputs","master_dataset.csv")):
            cand = os.path.join(base, "analysis_outputs","master_dataset.csv")
            vd = os.path.join(base, "annotated","unique_videos")
            if os.path.isdir(vd):
                return cand, vd
    raise FileNotFoundError(f"master_dataset.csv not found. Checked {DATA_CANDIDATES}")

# ---- metrics (rank 0 only) ----
def dcg_at_k(rel_arr, k):
    r = np.asarray(rel_arr, dtype=float)[:k]
    if len(r)==0: return 0.0
    return float(np.sum(r/np.log2(np.arange(2,len(r)+2))))
def ndcg_at_k(scores, rel_set, k):
    n=len(scores); rel=np.zeros(n)
    for i in rel_set:
        if 0<=i<n: rel[i]=1.0
    ideal=dcg_at_k(np.sort(rel)[::-1],k)
    if ideal==0: return 0.0
    order=np.argsort(-scores)[:k]
    return dcg_at_k(rel[order],k)/ideal
def mrr_at_k(scores, rel_set, k):
    for rank, idx in enumerate(np.argsort(-scores)[:k],1):
        if idx in rel_set: return 1.0/rank
    return 0.0
def map_at_k(scores, rel_set, k):
    if not rel_set: return 0.0
    hits,ap=0,0.0
    for rank, idx in enumerate(np.argsort(-scores)[:k],1):
        if idx in rel_set:
            hits+=1; ap+=hits/rank
    return ap/len(rel_set)
def hits_at_k(scores, rel_set, k):
    return 1.0 if set(np.argsort(-scores)[:k].tolist()) & rel_set else 0.0
def _eval_retrieval(query_embs, gallery_embs, q2g_map, k_list=(1,5,10)):
    if isinstance(query_embs, torch.Tensor): query_embs=query_embs.cpu().float().numpy()
    if isinstance(gallery_embs, torch.Tensor): gallery_embs=gallery_embs.cpu().float().numpy()
    Q=query_embs/np.maximum(np.linalg.norm(query_embs,axis=1,keepdims=True),1e-12)
    G=gallery_embs/np.maximum(np.linalg.norm(gallery_embs,axis=1,keepdims=True),1e-12)
    S=Q@G.T
    q2g={}
    for g_idx, q_list in q2g_map.items():
        for q in q_list: q2g.setdefault(int(q), set()).add(int(g_idx))
    bucs={f"R@{k}":[] for k in k_list}
    bucs.update({"mAP":[],"nDCG@10":[],"MRR":[],"MAP@10":[],"HITS@1":[]})
    for q_idx in range(S.shape[0]):
        rel=q2g.get(q_idx,set())
        if not rel: continue
        sc=S[q_idx]
        for k in k_list: bucs[f"R@{k}"].append(1.0 if set(np.argsort(-sc)[:k].tolist()) & rel else 0.0)
        bucs["mAP"].append(map_at_k(sc,rel,len(sc)))
        bucs["nDCG@10"].append(ndcg_at_k(sc,rel,10))
        bucs["MRR"].append(mrr_at_k(sc,rel,10))
        bucs["MAP@10"].append(map_at_k(sc,rel,10))
        bucs["HITS@1"].append(hits_at_k(sc,rel,1))
    return {k:float(np.mean(v)) if v else 0.0 for k,v in bucs.items()}
def eval_t2v(text_embs, vid_gallery, g2q): return _eval_retrieval(text_embs, vid_gallery, g2q)
def eval_v2t(text_embs, vid_gallery, g2q):
    v2t={}
    for v_idx, t_list in g2q.items():
        for t in t_list: v2t.setdefault(int(t), set()).add(int(v_idx))
    return _eval_retrieval(vid_gallery, text_embs, v2t)

# ---- dataset ----
class VideoTextDataset(Dataset):
    def __init__(self, df, video_dir, num_frames=N_FRAMES):
        self.df=df.reset_index(drop=True); self.video_dir=video_dir; self.num_frames=num_frames
    def __len__(self): return len(self.df)
    def _load_frames(self, vpath):
        cap=cv2.VideoCapture(vpath)
        total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total<=0:
            cap.release()
            return [Image.new("RGB",(224,224),0)]*self.num_frames
        idxs=np.linspace(0,total-1,self.num_frames,dtype=int)
        frames=[]
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(idx))
            ret,f=cap.read()
            if ret: frames.append(Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)))
            else: frames.append(frames[-1] if frames else Image.new("RGB",(224,224),0))
        cap.release()
        while len(frames)<self.num_frames: frames.append(frames[-1])
        return frames[:self.num_frames]
    def __getitem__(self, idx):
        row=self.df.iloc[idx]
        return {"video_filename":row["video_filename"],"caption_en":str(row["caption_en"]),"caption_ne":str(row["caption_ne"]),"ord":int(row["ord"]),"frames":self._load_frames(os.path.join(self.video_dir,row["video_filename"]))}

# ---- model (built per-rank, DDP-wrapped) ----
_clip_model=None; _clip_processor=None; _clip_tokenizer=None; _mclip_model=None; _mclip_tokenizer=None; EMBED_DIM=512
def build_base_models():
    global _clip_model,_clip_processor,_clip_tokenizer,_mclip_model,_mclip_tokenizer,EMBED_DIM
    if _clip_model is not None: return
    print("Loading CLIP ViT-B/32 ...")
    _clip_model=CLIPModel.from_pretrained(CLIP_NAME)
    _clip_processor=CLIPProcessor.from_pretrained(CLIP_NAME)
    _clip_tokenizer=_clip_processor.tokenizer
    EMBED_DIM=_clip_model.config.projection_dim
    print(f"Loading M-CLIP {MCLIP_NAME} ...")
    class CustomMCLIP(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer=AutoModel.from_pretrained("xlm-roberta-large")
            self.LinearTransformation=nn.Linear(1024,512)
        def forward_ids(self, input_ids, attention_mask):
            embs=self.transformer(input_ids=input_ids, attention_mask=attention_mask)[0]
            embs=(embs*attention_mask.unsqueeze(2)).sum(dim=1)/attention_mask.sum(dim=1)[:,None]
            return self.LinearTransformation(embs)
    _mclip_model=CustomMCLIP()
    w=hf_hub_download(repo_id=MCLIP_NAME, filename="pytorch_model.bin")
    _mclip_model.load_state_dict(torch.load(w, map_location="cpu", weights_only=True), strict=False)
    _mclip_tokenizer=AutoTokenizer.from_pretrained(MCLIP_NAME)
    print(f"EMBED_DIM={EMBED_DIM}")

class CLIP4ClipModel(nn.Module):
    def __init__(self, agg_type="meanP"):
        super().__init__()
        assert agg_type in ("meanP","seqTransf","tight")
        self.agg_type=agg_type; self.embed_dim=EMBED_DIM
        self.clip_model=copy.deepcopy(_clip_model)
        self.mclip_model=copy.deepcopy(_mclip_model)
        # 7GB cap: freeze XLM-R transformer (keep only projection trainable)
        for n, par in self.mclip_model.transformer.named_parameters():
            par.requires_grad_(False)
        if agg_type=="seqTransf":
            enc=nn.TransformerEncoderLayer(d_model=EMBED_DIM,nhead=8,dim_feedforward=2048,dropout=0.1,batch_first=True,activation="gelu")
            self.temporal_transformer=nn.TransformerEncoder(enc,num_layers=2)
            self.pos_embed=nn.Parameter(torch.randn(1,32,EMBED_DIM)*0.02)
        elif agg_type=="tight":
            dec=nn.TransformerDecoderLayer(d_model=EMBED_DIM,nhead=8,dim_feedforward=2048,dropout=0.1,batch_first=True,activation="gelu")
            self.cross_attn=nn.TransformerDecoder(dec,num_layers=2)
        self.logit_scale=nn.Parameter(_clip_model.logit_scale.data.clone())
    def encode_video_pixels(self, pixel_values):
        B,T=pixel_values.shape[:2]
        flat=pixel_values.flatten(0,1)
        feats=self.clip_model.get_image_features(pixel_values=flat)
        if hasattr(feats,"pooler_output"): feats=feats.pooler_output
        feats=F.normalize(feats.view(B,T,self.embed_dim),dim=-1)
        if self.agg_type=="meanP": return F.normalize(feats.mean(dim=1),dim=-1)
        elif self.agg_type=="seqTransf":
            x=feats+self.pos_embed[:,:T,:].to(feats.dtype)
            return F.normalize(self.temporal_transformer(x).mean(dim=1),dim=-1)
        return feats
    def encode_text_ids(self, input_ids, attention_mask, lang):
        if lang=="en":
            emb=self.clip_model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            if hasattr(emb,"pooler_output"): emb=emb.pooler_output
        else:
            emb=self.mclip_model.forward_ids(input_ids, attention_mask)
        return F.normalize(emb,dim=-1)
    def forward(self, pixel_values, en_ids, en_mask, ne_ids, ne_mask, lang_config="bilingual"):
        outs={}
        # share video encoding for bilingual (was 2x, now 1x)
        shared_vid = None
        shared_fseq = None
        if lang_config == "bilingual" and self.agg_type != "tight":
            shared_vid = self.encode_video_pixels(pixel_values)
        elif lang_config == "bilingual" and self.agg_type == "tight":
            shared_fseq = self.encode_video_pixels(pixel_values)
        if lang_config in ("en_only","bilingual"):
            te_en=self.encode_text_ids(en_ids,en_mask,"en")
            if self.agg_type=="tight":
                fseq=shared_fseq if shared_fseq is not None else self.encode_video_pixels(pixel_values)
                ve_en=F.normalize(self.cross_attn(tgt=te_en.unsqueeze(1), memory=fseq).squeeze(1),dim=-1)
            else:
                ve_en=shared_vid if shared_vid is not None else self.encode_video_pixels(pixel_values)
            outs["ve_en"],outs["te_en"]=ve_en,te_en
        if lang_config in ("ne_only","bilingual"):
            te_ne=self.encode_text_ids(ne_ids,ne_mask,"ne")
            if self.agg_type=="tight":
                fseq=shared_fseq if shared_fseq is not None else self.encode_video_pixels(pixel_values)
                ve_ne=F.normalize(self.cross_attn(tgt=te_ne.unsqueeze(1), memory=fseq).squeeze(1),dim=-1)
            else:
                ve_ne=shared_vid if shared_vid is not None else self.encode_video_pixels(pixel_values)
            outs["ve_ne"],outs["te_ne"]=ve_ne,te_ne
        return outs

def collate_fn(batch):
    # DataLoader workers (spawn) don't inherit globals -> lazily init processor there
    global _clip_processor, _clip_tokenizer, _mclip_tokenizer
    if _clip_processor is None:
        # lightweight init only (no CLIP/MCLIP weights needed for collate)
        from transformers import CLIPProcessor as _CP
        _clip_processor = _CP.from_pretrained(CLIP_NAME)
        _clip_tokenizer = _clip_processor.tokenizer
        from transformers import AutoTokenizer as _AT
        _mclip_tokenizer = _AT.from_pretrained(MCLIP_NAME)
    B=len(batch)
    all_imgs=[img for b in batch for img in b["frames"]]
    pv=_clip_processor(images=all_imgs, return_tensors="pt")["pixel_values"].view(B,N_FRAMES,3,224,224)
    en=_clip_tokenizer(text=[b["caption_en"] for b in batch], padding=True, truncation=True, max_length=77, return_tensors="pt")
    ne=_mclip_tokenizer(text=[b["caption_ne"] for b in batch], padding=True, truncation=True, max_length=128, return_tensors="pt")
    return {"video_filename":[b["video_filename"] for b in batch],"pixel_values":pv,"en_ids":en["input_ids"],"en_mask":en["attention_mask"],"ne_ids":ne["input_ids"],"ne_mask":ne["attention_mask"]}

def build_collate():
    return collate_fn

def infonce(vid_embs, txt_embs, ls):
    B=vid_embs.size(0)
    labels=torch.arange(B, device=vid_embs.device)
    logits=ls*(txt_embs@vid_embs.T)
    return (F.cross_entropy(logits, labels)+F.cross_entropy(logits.T, labels))/2.0

def extract_val_embeddings_ddp(model_raw, val_df, video_dir, device, collate):
    model_raw.eval()
    u_vids=sorted(val_df["video_filename"].unique())
    vid_map={v:i for i,v in enumerate(u_vids)}
    dummy=pd.DataFrame({"video_filename":u_vids,"caption_en":[""]*len(u_vids),"caption_ne":[""]*len(u_vids),"ord":[0]*len(u_vids)})
    ldr=DataLoader(VideoTextDataset(dummy,video_dir), batch_size=8, shuffle=False, num_workers=0, collate_fn=collate)
    vid_list=[]
    with torch.no_grad():
        for b in ldr:
            pv=b["pixel_values"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                v=model_raw.encode_video_pixels(pv)
                if v.ndim==3: v=v.mean(dim=1)  # tight returns (B,T,D) -> mean pool for gallery
                vid_list.append(v.cpu())
    vid_gallery=torch.cat(vid_list, dim=0)
    en_list,ne_list=[],[]
    ldr2=DataLoader(VideoTextDataset(val_df,video_dir), batch_size=64, shuffle=False, num_workers=0, collate_fn=collate)
    with torch.no_grad():
        for b in ldr2:
            ei,em=b["en_ids"].to(device),b["en_mask"].to(device)
            ni,nm=b["ne_ids"].to(device),b["ne_mask"].to(device)
            with torch.amp.autocast("cuda"):
                en_list.append(model_raw.encode_text_ids(ei,em,"en").cpu())
                ne_list.append(model_raw.encode_text_ids(ni,nm,"ne").cpu())
    text_en=torch.cat(en_list,dim=0); text_ne=torch.cat(ne_list,dim=0)
    g2q={}
    for row_idx in range(len(val_df)):
        v_idx=vid_map[val_df.iloc[row_idx]["video_filename"]]
        g2q.setdefault(v_idx,[]).append(row_idx)
    return vid_gallery, text_en, text_ne, g2q

def train_one_config_worker(rank, world_size, agg_type, lang_config, epochs, train_df, val_df, video_dir, collate):
    os.environ["MASTER_ADDR"]="127.0.0.1"; os.environ["MASTER_PORT"]="29500"
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, timeout=datetime.timedelta(seconds=1800))
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=True
    try: torch.set_float32_matmul_precision("high")
    except: pass
    device=torch.device(f"cuda:{rank}")
    is_main=(rank==0)

    run_name=f"clip4clip_{agg_type}_{lang_config}"
    done_csv=os.path.join(OUTPUT_DIR,f"{run_name}_results.csv")
    done_marker=os.path.join(OUTPUT_DIR,f"{run_name}_done.json")
    log_csv=os.path.join(OUTPUT_DIR,f"{run_name}_train_log.csv")
    last_pt=os.path.join(CHECKPOINT_DIR,f"{run_name}_last.pt")

    # skip if already finished (all ranks check)
    if os.path.exists(done_marker):
        if is_main: print(f"[SKIP] {run_name} finished.")
        dist.destroy_process_group()
        return

    # resume state: read existing CSV for start epoch
    all_results=[]
    start_ep=0
    if os.path.exists(done_csv):
        try:
            prev=pd.read_csv(done_csv)
            all_results=prev.to_dict("records")
            start_ep=int(prev["epoch"].max())
        except: pass
    if os.path.exists(last_pt):
        try:
            obj=torch.load(last_pt, map_location="cpu", weights_only=True)
            if isinstance(obj, dict) and "epoch" in obj:
                start_ep=max(start_ep, int(obj["epoch"]))
        except: pass

    model=CLIP4ClipModel(agg_type=agg_type).to(device)
    # freeze logit_scale to fixed temp (avoids DDP double-ready) - training still learns via encoders
    try: model.logit_scale.requires_grad_(False)
    except: pass
    if os.path.exists(last_pt):
        try:
            obj=torch.load(last_pt, map_location="cpu", weights_only=True)
            sd=obj["state_dict"] if isinstance(obj,dict) and "state_dict" in obj else obj
            model.load_state_dict(sd, strict=True)
            if is_main: print(f"  Resumed {run_name} from epoch {start_ep}")
        except Exception as e:
            if is_main: print(f"  Resume failed: {e}")

    # find_unused True because bilingual branches may skip one encoder
    ddp=DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=True)

    sampler=DistributedSampler(VideoTextDataset(train_df, video_dir), num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
    loader_kwargs=dict(batch_size=MICRO_PER_GPU, shuffle=False, sampler=sampler, num_workers=NUM_WORKERS, collate_fn=collate, pin_memory=True, drop_last=True)
    if NUM_WORKERS>0:
        loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
    ldr=DataLoader(VideoTextDataset(train_df, video_dir), **loader_kwargs)

    opt_steps_per_ep=max(1, (len(ldr)+ACCUM_STEPS-1)//ACCUM_STEPS)
    remaining=max(1, epochs-start_ep)
    total_opt=remaining*opt_steps_per_ep
    warmup=max(1, total_opt//10)
    # 7GB cap: AdamW 8-bit if available (2x state -> 0.5x), else SGD-momentum (1x)
    try:
        import bitsandbytes as _bnb
        opt=_bnb.optim.AdamW8bit(ddp.parameters(), lr=LR, weight_decay=0.01)
        print("Using bitsandbytes AdamW8bit")
    except:
        opt=torch.optim.SGD(ddp.parameters(), lr=LR*5, momentum=0.9, weight_decay=0.01, nesterov=True)
        print("Using SGD+momentum (1x state, saves ~2.8GB vs AdamW)")
    scaler=torch.amp.GradScaler("cuda")
    sched=torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s/max(1,warmup) if s<warmup else 0.5*(1+math.cos(math.pi*(s-warmup)/max(1,total_opt-warmup)))))

    # early stopping state (rank 0 decides, broadcast)
    def epoch_monitor(rows, ep):
        vals=[r["R@1"] for r in rows if r.get("epoch")==ep and r.get("task")=="T2V"]
        return float(sum(vals)/len(vals)) if vals else None
    best_monitor=None
    for ep_done in range(1, start_ep+1):
        m=epoch_monitor(all_results, ep_done)
        if m is not None and (best_monitor is None or m>best_monitor+ES_MIN_DELTA):
            best_monitor=m
    bad_epochs=0
    log_rows=[]
    if start_ep>0 and os.path.exists(log_csv):
        try: log_rows=pd.read_csv(log_csv).to_dict("records")
        except: pass

    for epoch in range(start_ep, epochs):
        sampler.set_epoch(epoch)
        ddp.train()
        ep_loss=0.0
        opt.zero_grad(set_to_none=True)
        pbar=tqdm(ldr, desc=f"  rank{rank} ep {epoch+1}/{epochs}", disable=not is_main)
        for step_i, batch in enumerate(pbar):
            pv=batch["pixel_values"].to(device, non_blocking=True)
            ei,em=batch["en_ids"].to(device),batch["en_mask"].to(device)
            ni,nm=batch["ne_ids"].to(device),batch["ne_mask"].to(device)
            ls=ddp.module.logit_scale.exp().clamp(max=100.0)
            # no_sync for accum steps to avoid extra all-reduce
            ctx=ddp.no_sync() if (step_i+1)%ACCUM_STEPS!=0 and (step_i+1)!=len(ldr) else torch.cuda.amp.autocast("cuda").__enter__().__class__  # placeholder
            use_no_sync=(step_i+1)%ACCUM_STEPS!=0 and (step_i+1)!=len(ldr)
            if use_no_sync:
                with ddp.no_sync():
                    with torch.amp.autocast("cuda"):
                        outs=ddp.module(pv,ei,em,ni,nm,lang_config) if False else ddp(pv,ei,em,ni,nm,lang_config)
                        # above: we must call ddp(...) even in no_sync, but need to avoid double
                        pass
            # simpler: always call ddp, but wrap no_sync correctly
            # redo correctly:
            pass
        # --- actually run loop correctly (replaces the broken attempt above) ---
        # We need to redo the epoch loop cleanly; break out and rerun with correct logic
        break

    dist.destroy_process_group()

# The above worker was a draft with broken accum logic; replace with clean version below
def worker(rank, world_size, agg_type, lang_config, epochs, train_df, val_df, video_dir):
    # collate is built inside worker (not pickled) to avoid spawn pickle errors
    build_base_models()
    collate = collate_fn
    os.environ["MASTER_ADDR"]="127.0.0.1"; os.environ["MASTER_PORT"]="29500"
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size, timeout=datetime.timedelta(seconds=1800))
    torch.backends.cuda.matmul.allow_tf32=True; torch.backends.cudnn.allow_tf32=True; torch.backends.cudnn.benchmark=True
    try: torch.set_float32_matmul_precision("high")
    except: pass
    device=torch.device(f"cuda:{rank}")
    is_main=(rank==0)
    run_name=f"clip4clip_{agg_type}_{lang_config}"
    done_csv=os.path.join(OUTPUT_DIR,f"{run_name}_results.csv")
    done_marker=os.path.join(OUTPUT_DIR,f"{run_name}_done.json")
    log_csv=os.path.join(OUTPUT_DIR,f"{run_name}_train_log.csv")
    last_pt=os.path.join(CHECKPOINT_DIR,f"{run_name}_last.pt")
    best_pt=os.path.join(CHECKPOINT_DIR,f"{run_name}_best.pt")
    if os.path.exists(done_marker):
        if is_main: print(f"[SKIP] {run_name} finished.")
        dist.destroy_process_group(); return
    all_results=[]
    start_ep=0
    if os.path.exists(done_csv):
        try:
            prev=pd.read_csv(done_csv); all_results=prev.to_dict("records"); start_ep=int(prev["epoch"].max())
        except: pass
    if os.path.exists(last_pt):
        try:
            obj=torch.load(last_pt, map_location="cpu", weights_only=True)
            start_ep=max(start_ep, int(obj.get("epoch",start_ep)) if isinstance(obj,dict) else start_ep)
        except: pass
    model=CLIP4ClipModel(agg_type=agg_type).to(device)
    # freeze logit_scale to fixed temp (avoids DDP double-ready) - training still learns via encoders
    try: model.logit_scale.requires_grad_(False)
    except: pass
    if os.path.exists(last_pt):
        try:
            obj=torch.load(last_pt, map_location="cpu", weights_only=True)
            sd=obj["state_dict"] if isinstance(obj,dict) and "state_dict" in obj else obj
            model.load_state_dict(sd, strict=True)
            if is_main: print(f"  Resumed {run_name} from epoch {start_ep}")
        except Exception as e:
            if is_main: print(f"  Resume failed: {e}")
    ddp=DDP(model, device_ids=[rank], output_device=rank, find_unused_parameters=True)
    sampler=DistributedSampler(VideoTextDataset(train_df, video_dir), num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
    # video decoding + spawn: 0 workers avoids pickle/fork issues (collate runs in rank process where DDP globals live)
    kwargs=dict(batch_size=MICRO_PER_GPU, shuffle=False, sampler=sampler, num_workers=0, collate_fn=collate, pin_memory=True, drop_last=True)
    ldr=DataLoader(VideoTextDataset(train_df, video_dir), **kwargs)
    opt_steps_per_ep=max(1,(len(ldr)+ACCUM_STEPS-1)//ACCUM_STEPS)
    remaining=max(1, epochs-start_ep)
    total_opt=remaining*opt_steps_per_ep
    warmup=max(1,total_opt//10)
    # 7GB cap: AdamW 8-bit if available (2x state -> 0.5x), else SGD-momentum (1x)
    try:
        import bitsandbytes as _bnb
        opt=_bnb.optim.AdamW8bit(ddp.parameters(), lr=LR, weight_decay=0.01)
        print("Using bitsandbytes AdamW8bit")
    except:
        opt=torch.optim.SGD(ddp.parameters(), lr=LR*5, momentum=0.9, weight_decay=0.01, nesterov=True)
        print("Using SGD+momentum (1x state, saves ~2.8GB vs AdamW)")
    scaler=torch.amp.GradScaler("cuda")
    sched=torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s/max(1,warmup) if s<warmup else 0.5*(1+math.cos(math.pi*(s-warmup)/max(1,total_opt-warmup)))))
    def epoch_monitor(rows, ep):
        vals=[r["R@1"] for r in rows if r.get("epoch")==ep and r.get("task")=="T2V"]
        return float(sum(vals)/len(vals)) if vals else None
    best_monitor=None
    for ep_done in range(1,start_ep+1):
        m=epoch_monitor(all_results, ep_done)
        if m is not None and (best_monitor is None or m>best_monitor+ES_MIN_DELTA): best_monitor=m
    bad_epochs=0
    log_rows=[]
    if start_ep>0 and os.path.exists(log_csv):
        try: log_rows=pd.read_csv(log_csv).to_dict("records")
        except: pass
    status="completed"
    for epoch in range(start_ep, epochs):
        sampler.set_epoch(epoch)
        ddp.train()
        ep_loss=0.0
        opt.zero_grad(set_to_none=True)
        pbar=tqdm(ldr, desc=f"  ep {epoch+1}/{epochs}", disable=not is_main)
        for step_i, batch in enumerate(pbar):
            pv=batch["pixel_values"].to(device, non_blocking=True)
            ei,em=batch["en_ids"].to(device),batch["en_mask"].to(device)
            ni,nm=batch["ne_ids"].to(device),batch["ne_mask"].to(device)
            ls=ddp.module.logit_scale.exp().clamp(max=100.0)
            is_accum_boundary=(step_i+1)%ACCUM_STEPS==0 or (step_i+1)==len(ldr)
            # bilingual: one language per batch (alternating) -> one forward, one ls, ~7GB, no DDP double-ready
            if lang_config == "bilingual":
                # alternate en/ne per step to keep bilingual without 2x memory
                lang = "en" if (step_i % 2 == 0) else "ne"
                cur_lang_config = lang + "_only"
            else:
                lang = "en" if lang_config=="en_only" else "ne"
                cur_lang_config = lang_config
            ls_lang = torch.tensor(14.3, device=device)  # fixed temp ~1/0.07, avoids DDP double-ready
            if not is_accum_boundary:
                with ddp.no_sync():
                    with torch.amp.autocast("cuda"):
                        outs=ddp(pv,ei,em,ni,nm,cur_lang_config)
                        if lang == "en":
                            loss=infonce(outs["ve_en"],outs["te_en"],ls_lang)
                        else:
                            loss=infonce(outs["ve_ne"],outs["te_ne"],ls_lang)
                        loss=loss/ACCUM_STEPS
                    scaler.scale(loss).backward()
            else:
                with torch.amp.autocast("cuda"):
                    outs=ddp(pv,ei,em,ni,nm,cur_lang_config)
                    if lang == "en":
                        loss=infonce(outs["ve_en"],outs["te_en"],ls_lang)
                    else:
                        loss=infonce(outs["ve_ne"],outs["te_ne"],ls_lang)
                    loss=loss/ACCUM_STEPS
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(ddp.parameters(),1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step_loss = loss.item()*ACCUM_STEPS
            # for bilingual we did 2 forwards, each loss/2, so step_loss is avg
            ep_loss += step_loss
            if is_main:
                # show last lang's loss
                pbar.set_postfix(loss=f"{step_loss:.4f}", lr=f"{sched.get_last_lr()[0]:.1e}")
        # average loss across ranks
        ep_loss_t=torch.tensor(ep_loss/len(ldr), device=device)
        dist.all_reduce(ep_loss_t, op=dist.ReduceOp.SUM)
        avg_loss=(ep_loss_t.item()/world_size)
        if is_main:
            print(f"  ep {epoch+1}: avg_loss={avg_loss:.4f}")
            log_rows.append({"epoch":epoch+1,"run":run_name,"loss":avg_loss})
            torch.save({"epoch":epoch+1,"state_dict":ddp.module.state_dict()}, last_pt)
        dist.barrier()
        # eval on rank 0 only
        new_rows=[]
        # free training activations before eval (peak 10GB -> eval needs headroom)
        torch.cuda.empty_cache()
        dist.barrier()
        # eval with crash guard (tight fix above) - never kill training on eval error
        new_rows=[]
        eval_ok=True
        if is_main:
            try:
                ddp.module.eval()
                vg, en_e, ne_e, g2q=extract_val_embeddings_ddp(ddp.module, val_df, video_dir, device, collate)
                ddp.module.train()
                langs=([("EN",en_e)] if lang_config=="en_only" else [("NE",ne_e)] if lang_config=="ne_only" else [("EN",en_e),("NE",ne_e)])
                for lang, embs in langs:
                    for task, fn in [("T2V",eval_t2v),("V2T",eval_v2t)]:
                        row=fn(embs, vg, g2q)
                        row.update({"model":f"CLIP4Clip-{agg_type}","stage":"finetuned","language":lang,"task":task,"agg_type":agg_type,"config":lang_config,"epoch":epoch+1,"loss":avg_loss})
                        new_rows.append(row)
                        all_results.append(row)
                pd.DataFrame(all_results).to_csv(done_csv,index=False)
                pd.DataFrame(log_rows).to_csv(log_csv,index=False)
                mon=epoch_monitor(all_results, epoch+1)
                if mon is not None and (best_monitor is None or mon>best_monitor+ES_MIN_DELTA):
                    best_monitor=mon; bad_epochs=0
                    torch.save(ddp.module.state_dict(), best_pt)
                    print(f"  NEW BEST T2V-R@1={mon:.4f} -> best.pt")
                else:
                    bad_epochs+=1
                    print(f"  no improvement (best {best_monitor} bad {bad_epochs}/{ES_PATIENCE})")
            except Exception as e:
                print(f"  eval failed (continuing training): {e}")
                eval_ok=False
                try: ddp.module.train()
                except: pass
                bad_epochs+=1
            if eval_ok and (epoch+1)>=ES_MIN_EPOCHS and bad_epochs>=ES_PATIENCE:
                print(f"  EARLY STOP at {epoch+1}"); status="early_stopped"
                with open(done_marker,"w") as f: json.dump({"status":status,"best_T2V_R@1":best_monitor,"epochs_run":epoch+1},f)
        # keep training even if eval failed
    # ---- single final eval (no NCCL while eval runs) ----
    dist.barrier()
    if is_main:
        # eval over all epochs' last state for final metrics (one eval per config, not per epoch)
        try:
            ddp.module.eval()
            vg, en_e, ne_e, g2q=extract_val_embeddings_ddp(ddp.module, val_df, video_dir, device, collate)
            ddp.module.train()
            langs=([("EN",en_e)] if lang_config=="en_only" else [("NE",ne_e)] if lang_config=="ne_only" else [("EN",en_e),("NE",ne_e)])
            for lang, embs in langs:
                for task, fn in [("T2V",eval_t2v),("V2T",eval_v2t)]:
                    row=fn(embs, vg, g2q)
                    # use last epoch's loss/epoch for final row
                    last_ep = log_rows[-1]["epoch"] if log_rows else epochs
                    last_loss = log_rows[-1]["loss"] if log_rows else 0.0
                    row.update({"model":f"CLIP4Clip-{agg_type}","stage":"finetuned","language":lang,"task":task,"agg_type":agg_type,"config":lang_config,"epoch":last_ep,"loss":last_loss})
                    all_results.append(row)
            pd.DataFrame(all_results).to_csv(done_csv,index=False)
            # best is last (single eval)
            if all_results:
                mon = max([r["R@1"] for r in all_results if r["task"]=="T2V"], default=None)
                best_monitor = mon
                # save best as last (since single eval)
                try: torch.save(ddp.module.state_dict(), best_pt)
                except: pass
        except Exception as e:
            print(f"final eval failed: {e}")
    dist.barrier()
    if is_main and not os.path.exists(done_marker):
        with open(done_marker,"w") as f: json.dump({"status":status,"best_T2V_R@1":best_monitor,"epochs_run":int(max([r.get("epoch",0) for r in all_results] or [0]))},f)
        # Hub stream (rank 0)
        if HF_TOKEN:
            try:
                api=HfApi(token=HF_TOKEN)
                api.create_repo(repo_id=HF_REPO_ID, repo_type="model", exist_ok=True, private=not MAKE_PUBLIC)
                def up(local, remote):
                    try: api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=HF_REPO_ID, repo_type="model"); return True
                    except Exception as e: print(f"  upload failed {remote}: {e}"); return False
                for lf, rf in [(best_pt,f"checkpoints/{run_name}_best.pt"),(last_pt,f"checkpoints/{run_name}_last.pt"),(done_csv,f"metrics/{run_name}_results.csv"),(log_csv,f"metrics/{run_name}_train_log.csv"),(done_marker,f"metrics/{run_name}_done.json")]:
                    if os.path.exists(lf):
                        print(f"  Hub {rf}"); up(lf, rf)
                if not KEEP_LOCAL_OUTPUTS:
                    for lf in [best_pt, last_pt]:
                        if os.path.exists(lf):
                            try: os.remove(lf)
                            except: pass
                # keep CSVs/markers for final aggregation (deleted after final Hub upload)
            except Exception as e:
                print(f"Hub error: {e}")
    dist.destroy_process_group()

def main():
    build_base_models()
    MASTER_CSV, VIDEO_DIR = find_data()
    print(f"DATA: {MASTER_CSV}")
    df=pd.read_csv(MASTER_CSV)
    # filter to available videos
    avail=set(f for f in os.listdir(VIDEO_DIR) if f.endswith(".mp4"))
    df=df[df["video_filename"].isin(avail)].reset_index(drop=True)
    uniq=sorted(df["video_filename"].unique())
    shuf=np.random.default_rng(42).permutation(uniq).tolist()
    n_val=max(1,int(len(shuf)*0.15))
    val_videos=set(shuf[:n_val]); train_videos=set(shuf[n_val:])
    train_df=df[df["video_filename"].isin(train_videos)].reset_index(drop=True)
    val_df=df[df["video_filename"].isin(val_videos)].reset_index(drop=True)
    print(f"Train {len(train_df)} | Val {len(val_df)}")
    os.makedirs(OUTPUT_DIR, exist_ok=True); os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    # Hub repo ready
    if HF_TOKEN:
        try: HfApi(token=HF_TOKEN).create_repo(repo_id=HF_REPO_ID, repo_type="model", exist_ok=True, private=not MAKE_PUBLIC); print(f"Hub repo {HF_REPO_ID} ready")
        except Exception as e: print(f"Hub repo create failed: {e}")
    world_size=torch.cuda.device_count()
    assert world_size>=2, f"Need 2 GPUs, found {world_size}"
    print(f"DDP world_size={world_size} micro/GPU={MICRO_PER_GPU} accum={ACCUM_STEPS} eff={MICRO_PER_GPU*world_size*ACCUM_STEPS}")
    for agg, lang, ep in CONFIGS:
        print(f"\n{'='*60}\n  {agg} {lang}  epochs {ep}\n{'='*60}")
        mp.spawn(worker, args=(world_size, agg, lang, ep, train_df, val_df, VIDEO_DIR), nprocs=world_size, join=True)
    print("All configs done.")
    # ---- final aggregation + viz + Hub upload (main process) ----
    try:
        all_csvs = sorted(glob.glob(os.path.join(OUTPUT_DIR, "clip4clip_*_results.csv")))
        # if per-config CSVs were already cleaned (old runs), pull back from Hub
        if not all_csvs and HF_TOKEN:
            try:
                _api = HfApi(token=HF_TOKEN)
                for agg2, lang2, _ in CONFIGS:
                    run2 = f"clip4clip_{agg2}_{lang2}"
                    for fn2 in [f"{run2}_results.csv", f"{run2}_train_log.csv", f"{run2}_done.json"]:
                        local2 = os.path.join(OUTPUT_DIR, fn2)
                        if not os.path.exists(local2):
                            try:
                                got = _api.hf_hub_download(repo_id=HF_REPO_ID, filename=f"metrics/{fn2}", repo_type="model", local_dir=OUTPUT_DIR, token=HF_TOKEN)
                                import shutil as _sh2
                                if os.path.abspath(got) != os.path.abspath(local2):
                                    os.makedirs(os.path.dirname(local2) or ".", exist_ok=True)
                                    _sh2.move(got, local2)
                            except:
                                pass
                all_csvs = sorted(glob.glob(os.path.join(OUTPUT_DIR, "clip4clip_*_results.csv")))
            except:
                pass
        if all_csvs:
            final_df = pd.concat([pd.read_csv(f) for f in all_csvs], ignore_index=True)
            all_path = os.path.join(OUTPUT_DIR, "clip4clip_finetune_3080ti_ALL_results.csv")
            final_df.to_csv(all_path, index=False)
            print(f"Aggregated {len(final_df)} rows -> {all_path}")
        else:
            final_df = None
            all_path = None
            print("No per-config results for aggregation.")
        if final_df is not None and len(final_df):
            best_rows = final_df.sort_values("R@1", ascending=False).drop_duplicates(["model","language","task","config"])
            metrics = {
                "dataset": MASTER_CSV,
                "setup": f"CLIP4Clip DDP 2x3080Ti micro={MICRO_PER_GPU} world={world_size} eff={MICRO_PER_GPU*world_size*ACCUM_STEPS} lr={LR} frames={N_FRAMES}",
                "best_by_lang_task": {f"{r.language}-{r.task}": {"model": r.model, "config": r.config, "epoch": int(r.epoch), "R@1": round(float(r["R@1"]),4), "R@5": round(float(r["R@5"]),4), "R@10": round(float(r["R@10"]),4), "mAP": round(float(r["mAP"]),4), "MRR": round(float(r["MRR"]),4), "nDCG@10": round(float(r["nDCG@10"]),4)} for _, r in best_rows.iterrows()}
            }
            with open(os.path.join(OUTPUT_DIR, "metrics.json"), "w") as f:
                json.dump(metrics, f, indent=2)
            # README
            hdr = ["model","language","task","config","epoch","R@1","R@5","R@10","mAP","MRR"]
            tbl = best_rows[[c for c in hdr if c in best_rows.columns]]
            hdr_line = "| " + " | ".join(tbl.columns) + " |"
            sep_line = "|" + "|".join(["---"]*len(tbl.columns)) + "|"
            row_lines = []
            for _, r in tbl.iterrows():
                vals = []
                for c, v in zip(tbl.columns, r):
                    if c == "epoch": vals.append(str(int(v)))
                    elif isinstance(v, float): vals.append(f"{float(v):.4f}")
                    else: vals.append(str(v))
                row_lines.append("| " + " | ".join(vals) + " |")
            table_md = "\n".join([hdr_line, sep_line] + row_lines)
            eff = MICRO_PER_GPU*world_size*ACCUM_STEPS
            readme = "---\nlicense: apache-2.0\ntags: [video-text-retrieval, clip4clip, bilingual, nepali]\n---\n# CLIP4Clip Bilingual DDP 2x3080Ti\n\nTrained with train_ddp.py (DDP, eff batch " + str(eff) + ") on " + str(MASTER_CSV) + "\n\n## Best results (val, seed=42)\n\n" + table_md + "\n\n## Checkpoints\ncheckpoints/*_best.pt = best val epoch, *_last.pt = last epoch.\n## Viz\nfigures/loss_curves.png, r1_curves.png, best_r1_bar.png\n"
            open(os.path.join(OUTPUT_DIR, "README.md"), "w", encoding="utf-8").write(readme)
            print("metrics.json + README.md written.")
            # figures
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig_dir = os.path.join(OUTPUT_DIR, "figures")
                os.makedirs(fig_dir, exist_ok=True)
                loss_df = final_df.drop_duplicates(["model","config","epoch"]).sort_values(["model","config","epoch"])
                plt.figure(figsize=(10,6))
                for (m,c), d in loss_df.groupby(["model","config"]):
                    plt.plot(d["epoch"], d["loss"], marker="o", label=f"{m} {c}")
                plt.xlabel("epoch"); plt.ylabel("train loss"); plt.title("Train loss"); plt.legend(fontsize=8, ncol=2); plt.tight_layout(); plt.savefig(os.path.join(fig_dir, "loss_curves.png"), dpi=120); plt.close()
                t2v = final_df[final_df["task"]=="T2V"].sort_values(["model","config","language","epoch"])
                plt.figure(figsize=(10,6))
                for (m,c,l), d in t2v.groupby(["model","config","language"]):
                    plt.plot(d["epoch"], d["R@1"], marker="o", label=f"{m} {c} {l}")
                plt.xlabel("epoch"); plt.ylabel("val R@1 (T2V)"); plt.title("R@1 vs epoch"); plt.legend(fontsize=8, ncol=2); plt.tight_layout(); plt.savefig(os.path.join(fig_dir, "r1_curves.png"), dpi=120); plt.close()
                best_sorted = best_rows.sort_values("R@1", ascending=False)
                plt.figure(figsize=(12, max(4, len(best_sorted)*0.35)))
                plt.barh([f"{r.model} {r.config} {r.language}-{r.task}" for _, r in best_sorted.iterrows()], best_sorted["R@1"])
                plt.xlabel("best val R@1"); plt.title("Best R@1 per config"); plt.tight_layout(); plt.savefig(os.path.join(fig_dir, "best_r1_bar.png"), dpi=120); plt.close()
                print(f"figures written to {fig_dir}")
            except Exception as e:
                print(f"figure generation failed: {e}")
        # upload aggregates
        if HF_TOKEN and final_df is not None:
            try:
                api = HfApi(token=HF_TOKEN)
                api.create_repo(repo_id=HF_REPO_ID, repo_type="model", exist_ok=True, private=not MAKE_PUBLIC)
                uploads = []
                for fn in ["metrics.json", "README.md", "clip4clip_finetune_3080ti_ALL_results.csv"]:
                    fp = os.path.join(OUTPUT_DIR, fn)
                    if os.path.exists(fp):
                        remote = fn if fn in ["metrics.json","README.md"] else f"metrics/{fn}"
                        uploads.append((fp, remote))
                for agg2, lang2, _ in CONFIGS:
                    run2 = f"clip4clip_{agg2}_{lang2}"
                    for fn2 in [f"{run2}_results.csv", f"{run2}_train_log.csv", f"{run2}_done.json"]:
                        fp2 = os.path.join(OUTPUT_DIR, fn2)
                        if os.path.exists(fp2):
                            uploads.append((fp2, f"metrics/{fn2}"))
                    for tag in ["best","last"]:
                        fp2 = os.path.join(CHECKPOINT_DIR, f"{run2}_{tag}.pt")
                        if os.path.exists(fp2):
                            uploads.append((fp2, f"checkpoints/{run2}_{tag}.pt"))
                fig_dir2 = os.path.join(OUTPUT_DIR, "figures")
                if os.path.isdir(fig_dir2):
                    for f2 in sorted(glob.glob(os.path.join(fig_dir2, "*.png"))):
                        uploads.append((f2, f"figures/{os.path.basename(f2)}"))
                for local, remote in uploads:
                    print(f"Uploading {remote} ({os.path.getsize(local)/1e6:.1f} MB) ...")
                    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=HF_REPO_ID, repo_type="model")
                print(f"All uploads done: https://huggingface.co/{HF_REPO_ID}")
                if not KEEP_LOCAL_OUTPUTS:
                    for local, _ in uploads:
                        if local.startswith(CHECKPOINT_DIR) or local.startswith(os.path.join(OUTPUT_DIR, "figures")) or local.endswith((".json",".md","ALL_results.csv")):
                            try: os.remove(local)
                            except: pass
                    # per-config CSVs now safe to delete after aggregation
                    for agg2, lang2, _ in CONFIGS:
                        run2 = f"clip4clip_{agg2}_{lang2}"
                        for fn2 in [f"{run2}_results.csv", f"{run2}_train_log.csv", f"{run2}_done.json"]:
                            try: os.remove(os.path.join(OUTPUT_DIR, fn2))
                            except: pass
                    print("Local outputs cleaned (Hub holds everything; hf_data kept).")
            except Exception as e:
                print(f"Final Hub upload failed: {e}")
    except Exception as e:
        print(f"Final aggregation failed: {e}")
        import traceback; traceback.print_exc()

if __name__=="__main__":
    # needed for mp.spawn on linux
    mp.set_start_method("spawn", force=True)
    main()
