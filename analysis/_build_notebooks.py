# -*- coding: utf-8 -*-
"""Builds a single combined analysis notebook for the bilingual
video-text retrieval dataset."""
import os
import nbformat as nbf

DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(DIR, "full_analysis.ipynb")


def md(t):
    return nbf.v4.new_markdown_cell(t)

def code(t):
    return nbf.v4.new_code_cell(t)

C = []

# ═══════════════════════════════════════════════════════════════
C.append(md("""\
# Bilingual Video-Text Retrieval Dataset — Full Analysis

Single-notebook pipeline covering **data assembly, quality audit, video
statistics, category discovery, caption linguistics, and zero-shot retrieval
baseline** for the REGICON paper.

| Section | What it produces | GPU? |
|---------|------------------|------|
| 1–2 | `master_dataset.csv`, `quality_report.json` | No |
| 3 | `video_metadata.csv`, `split_ids.csv`, `near_duplicates.csv` | No |
| 4 | `video_categories.csv`, CLIP keyframe embeddings | Yes |
| 5 | `alignment_report.csv`, M-CLIP text embeddings | Yes |
| 6 | `retrieval_results.csv`, `modality_gap.json` | Yes |

Upload the dataset so it contains `english.csv`, `nepali.csv`, and
`annotated/unique_videos/*.mp4`, then set `DATA_ROOT` below.
"""))

# ═══════════════════════════════════════════════════════════════
# SECTION 1 — SETUP
# ═══════════════════════════════════════════════════════════════
C.append(md("## 1. Setup & config"))

C.append(code("""\
import os, re, json, unicodedata, warnings, sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")

# ===================== CONFIG: EDIT THESE =====================
DATA_ROOT    = "/kaggle/input/datasets/shivramsaud/video-clip"
LOCAL_FALLBACK = "D:/t2v_v2t/dataset/annotated"

if os.path.isdir(DATA_ROOT):
    ROOT       = DATA_ROOT
    OUTPUT_DIR = "/kaggle/working/outputs"
else:
    ROOT = LOCAL_FALLBACK
    print("[config] DATA_ROOT not found -> using LOCAL_FALLBACK")
    OUTPUT_DIR = os.path.join(os.path.dirname(LOCAL_FALLBACK), "analysis_outputs")

FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

EN_CSV    = os.path.join(ROOT, "english.csv")
NE_CSV    = os.path.join(ROOT, "nepali.csv")

# Kaggle layout:  ROOT/annotated/unique_videos/
# Local layout:   ROOT/unique_videos/
_ann = os.path.join(ROOT, "annotated", "unique_videos")
if os.path.isdir(_ann):
    VIDEO_DIR = _ann
else:
    VIDEO_DIR = os.path.join(ROOT, "unique_videos")

print(f"ROOT       = {ROOT}")
print(f"OUTPUT_DIR = {OUTPUT_DIR}")
print(f"EN_CSV     = {EN_CSV}")
print(f"NE_CSV     = {NE_CSV}")
print(f"VIDEO_DIR  = {VIDEO_DIR}")
"""))

C.append(code("""\
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

def ensure_pkgs(pairs):
    import importlib, subprocess
    for pip_name, mod in pairs:
        try: importlib.import_module(mod)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])

ensure_pkgs([("open_clip_torch", "open_clip"),
             ("multilingual-clip", "multilingual_clip"),
             ("sentencepiece", "sentencepiece"),
             ("umap-learn", "umap"),
             ("wordcloud", "wordcloud")])
print("dependencies ready")
"""))

# ═══════════════════════════════════════════════════════════════
# SECTION 2 — LOAD + CLEAN + BUILD MASTER
# ═══════════════════════════════════════════════════════════════
C.append(md("## 2. Load, clean & build master dataset"))

C.append(code("""\
def load_captions(path, col):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\\n")
            if not line.strip():
                continue
            fn, _, cap = line.partition(",")
            rows.append((fn.strip(), cap.strip()))
    return pd.DataFrame(rows, columns=["video_filename", col])

def norm_text(s):
    s = unicodedata.normalize("NFC", str(s))
    s = re.sub(r"\\s+", " ", s).strip()
    return s

en = load_captions(EN_CSV, "caption_en")
ne = load_captions(NE_CSV, "caption_ne")
print(f"Raw: EN {len(en):,} rows ({en['video_filename'].nunique()} videos)  |  NE {len(ne):,} rows ({ne['video_filename'].nunique()} videos)")
"""))

C.append(code("""\
# ── Clean: drop junk rows ─────────────────────────────────────
folder_videos = set(os.listdir(VIDEO_DIR)) if os.path.isdir(VIDEO_DIR) else set()

# 1) "In the video" is a corrupted entry — caption contains a merged filename
JUNK_NAME = "In the video"
en = en[en["video_filename"] != JUNK_NAME].reset_index(drop=True)
ne = ne[ne["video_filename"] != JUNK_NAME].reset_index(drop=True)

# 2) Drop videos whose files are missing (shouldn't happen after above)
en = en[en["video_filename"].isin(folder_videos)].reset_index(drop=True)
ne = ne[ne["video_filename"].isin(folder_videos)].reset_index(drop=True)

print(f"Cleaned: EN {len(en):,} rows ({en['video_filename'].nunique()} videos)  |  NE {len(ne):,} rows ({ne['video_filename'].nunique()} videos)")
print(f"Videos in folder: {len(folder_videos)}")
"""))

C.append(code("""\
# ── Build master (bilingual pairs) ────────────────────────────
en = en.copy(); ne = ne.copy()
en["caption_en"] = en["caption_en"].map(norm_text)
ne["caption_ne"] = ne["caption_ne"].map(norm_text)
en["ord"] = en.groupby("video_filename").cumcount()
ne["ord"] = ne.groupby("video_filename").cumcount()

master = en.merge(ne, on=["video_filename", "ord"], how="inner")
master = master[master["video_filename"].isin(folder_videos)].reset_index(drop=True)

# video-level summary
vids = (master.groupby("video_filename")
              .agg(n_pairs=("ord", "size"), has_file=("video_filename", lambda _: True))
              .reset_index())
all_vids = sorted(set(en["video_filename"]) | set(ne["video_filename"]) | folder_videos)
vids = vids.set_index("video_filename").reindex(all_vids)
vids["n_en"] = en.groupby("video_filename").size().reindex(vids.index).fillna(0).astype(int)
vids["n_ne"] = ne.groupby("video_filename").size().reindex(vids.index).fillna(0).astype(int)
vids["has_file"] = vids.index.isin(folder_videos)
vids["n_pairs"] = vids["n_pairs"].fillna(0).astype(int)
vids = vids.reset_index().rename(columns={"index": "video_filename"})

print(f"Master: {len(master):,} bilingual pairs across {master['video_filename'].nunique()} videos")
print(f"Videos with EN+NE+file: {(vids['has_file'] & (vids['n_en']>0) & (vids['n_ne']>0)).sum()}")
print(f"Videos with NO caption: {(~vids['has_file']).sum()}")
"""))

C.append(code("""\
# save
master.to_csv(os.path.join(OUTPUT_DIR, "master_dataset.csv"), index=False, encoding="utf-8")
vids.to_csv(os.path.join(OUTPUT_DIR, "video_master.csv"), index=False, encoding="utf-8")
print("Saved master_dataset.csv + video_master.csv")
master.head(3)
"""))

# ═══════════════════════════════════════════════════════════════
# SECTION 3 — COVERAGE AUDIT
# ═══════════════════════════════════════════════════════════════
C.append(md("## 3. Coverage audit (Q1 / Q2)"))

C.append(code("""\
# Q1 — does every video have captions?
en_vids = set(en["video_filename"].unique())
ne_vids = set(ne["video_filename"].unique())
both    = en_vids & ne_vids
in_both = both & folder_videos

print("=" * 70)
print("Q1: Are there captions for every video?")
print("=" * 70)
print(f"  Video files in folder           : {len(folder_videos)}")
print(f"  with English caption            : {len(en_vids & folder_videos)}")
print(f"  with Nepali  caption            : {len(ne_vids & folder_videos)}")
print(f"  with EN **and** NE captions     : {len(in_both)}")
print(f"  with NO caption at all          : {len(folder_videos - en_vids - ne_vids)}")
print()

# Q2 — equal EN/NE counts per video?
en_counts = en.groupby("video_filename").size().rename("n_en")
ne_counts = ne.groupby("video_filename").size().rename("n_ne")
counts = pd.concat([en_counts, ne_counts], axis=1).fillna(0).astype(int)
mismatch = counts[counts["n_en"] != counts["n_ne"]]
print("=" * 70)
print("Q2: Equal amounts of captions per video (EN vs NE)?")
print("=" * 70)
print(f"  Most common EN count: {en_counts.value_counts().idxmin() if len(en_counts) else 'N/A'}")
print(f"  Most common NE count: {ne_counts.value_counts().idxmin() if len(ne_counts) else 'N/A'}")
print(f"  Videos where EN count != NE count: {len(mismatch)}")
if len(mismatch):
    print(mismatch.to_string())
"""))

C.append(code("""\
# ordinal pairing check
merged = en[["video_filename", "ord"]].merge(ne[["video_filename", "ord"]], on=["video_filename", "ord"], how="outer", indicator=True)
print(merged["_merge"].value_counts().to_string())
unpaired = merged[merged["_merge"] != "both"]
if len(unpaired):
    print(f"\\nUnpaired rows: {len(unpaired)}")
    print(unpaired.to_string())
"""))

C.append(code("""\
# duplicates
for col, label in [("caption_en", "EN"), ("caption_ne", "NE")]:
    df = en if col == "caption_en" else ne
    dup = df.duplicated(subset=["video_filename", col], keep=False).sum()
    n_vids = df[df.duplicated(subset=["video_filename", col], keep=False)]["video_filename"].nunique()
    print(f"[{label}] duplicate rows: {dup:,}  |  videos affected: {n_vids}")
"""))

C.append(code("""\
# quality report
report = {
    "n_video_files": int(len(folder_videos)),
    "n_en_caption_rows": int(len(en)),
    "n_ne_caption_rows": int(len(ne)),
    "n_en_unique_videos": int(en["video_filename"].nunique()),
    "n_ne_unique_videos": int(ne["video_filename"].nunique()),
    "n_videos_with_en_and_ne_and_file": int(in_both.__len__()),
    "n_bilingual_pairs": int(len(master)),
    "n_videos_no_caption": int(len(folder_videos - en_vids - ne_vids)),
    "n_videos_count_mismatch": int(len(mismatch)),
    "n_duplicate_en_rows": int(en.duplicated(subset=["video_filename", "caption_en"]).sum()),
    "n_duplicate_ne_rows": int(ne.duplicated(subset=["video_filename", "caption_ne"]).sum()),
}
json.dump(report, open(os.path.join(OUTPUT_DIR, "quality_report.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(json.dumps(report, indent=2))
"""))

# ═══════════════════════════════════════════════════════════════
# SECTION 4 — VIDEO STATISTICS
# ═══════════════════════════════════════════════════════════════
C.append(md("## 4. Video statistics & near-duplicate detection"))

C.append(code("""\
import cv2
from PIL import Image
from tqdm.auto import tqdm

def get_meta(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release(); return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = total / fps if fps > 0 else 0
    cap.release()
    return {"width": w, "height": h, "fps": round(fps, 2),
            "duration_s": round(dur, 3), "n_frames": total,
            "aspect": round(w / h, 3) if h else np.nan,
            "source": os.path.basename(os.path.dirname(path))}

rows = []
for fn in tqdm(sorted(os.listdir(VIDEO_DIR)), desc="metadata"):
    rows.append({"video_filename": fn, **get_meta(os.path.join(VIDEO_DIR, fn))})
meta = pd.DataFrame(rows)
meta.to_csv(os.path.join(OUTPUT_DIR, "video_metadata.csv"), index=False, encoding="utf-8")
print(f"Metadata: {len(meta)} videos")
meta.describe().round(2)
"""))

C.append(code("""\
import imagehash

def sample_frames_phash(path, n=3):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release(); return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release(); return None
    idxs = np.linspace(0, total - 1, n).astype(int)
    hs = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            pil = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            hs.append(imagehash.phash(pil, hash_size=8))
    cap.release()
    return [int(str(h), 16) for h in hs] if hs else None

hash_rows = {}
for fn in tqdm(sorted(os.listdir(VIDEO_DIR)), desc="hashing"):
    h = sample_frames_phash(os.path.join(VIDEO_DIR, fn))
    if h:
        hash_rows[fn] = h

fns = list(hash_rows)
H = np.array([hash_rows[f] for f in fns], dtype=np.uint64)
n = len(fns)
print(f"Hashed {n} clips")

def hamming(a, b):
    return bin(int(a) ^ int(b)).count("1")

near = []
for k in range(3):
    v = H[:, k]
    for i in range(n):
        for j in range(i + 1, n):
            d = hamming(v[i], v[j])
            if d <= 10:
                near.append((fns[i], fns[j], k, d))

ndf = pd.DataFrame(near, columns=["video_a", "video_b", "frame_pos", "hamming"])
ndf.to_csv(os.path.join(OUTPUT_DIR, "near_duplicates.csv"), index=False, encoding="utf-8")
print(f"Near-duplicate pairs (hamming<=10): {len(ndf)}")
"""))

C.append(code("""\
# source grouping
def get_source(fn):
    parts = fn.split("_")
    return parts[0] if parts else fn

meta["source"] = meta["video_filename"].apply(get_source)
src = meta.groupby("source").agg(n_clips=("video_filename", "size"),
                                 mean_dur=("duration_s", "mean"),
                                 total_dur=("duration_s", "sum")).sort_values("n_clips", ascending=False)
print(f"Distinct sources: {len(src)}")
print(src.head(15).to_string())
"""))

C.append(code("""\
# source-level train/val split (stratified by source)
split_rows = []
for src, grp in meta.groupby("source"):
    vids = sorted(grp["video_filename"].tolist())
    n = len(vids)
    n_val = max(1, int(np.ceil(n * 0.15)))
    rng = np.random.default_rng(hash(src) % 2**31)
    val_vids = set(rng.choice(vids, size=n_val, replace=False))
    for v in vids:
        split_rows.append({"video_filename": v, "split": "val" if v in val_vids else "train"})
split_df = pd.DataFrame(split_rows)
split_df.to_csv(os.path.join(OUTPUT_DIR, "split_ids.csv"), index=False, encoding="utf-8")
print(split_df["split"].value_counts().to_string())
"""))

# ═══════════════════════════════════════════════════════════════
# SECTION 5 — CATEGORY DISCOVERY (GPU)
# ═══════════════════════════════════════════════════════════════
C.append(md("""\
## 5. Category discovery via visual embeddings (GPU)

Embeds 8 keyframes per video with frozen CLIP ViT-B/32, clusters with KMeans
(silhouette-based k), then maps clusters to human category names.
"""))

C.append(code("""\
import open_clip
from PIL import Image

NUM_FRAMES = 8
EMB_FILE   = os.path.join(OUTPUT_DIR, "video_keyframe_clip_emb.npy")
IDS_FILE   = os.path.join(OUTPUT_DIR, "video_embed_ids.json")

model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
model = model.to(DEVICE).eval()
print("CLIP ViT-B/32 loaded")

def extract_frames(path, num_frames=NUM_FRAMES):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release(); return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release(); return None
    idxs = np.linspace(0, total - 1, num_frames).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)) if ok else Image.new("RGB", (224, 224)))
    cap.release()
    while len(frames) < num_frames:
        frames.append(Image.new("RGB", (224, 224)))
    return frames

@torch.no_grad()
def encode_frames(frames):
    imgs = torch.stack([preprocess(f) for f in frames]).to(DEVICE)
    feats = model.encode_image(imgs)
    return torch.nn.functional.normalize(feats, p=2, dim=1).cpu().numpy()

if os.path.exists(EMB_FILE) and os.path.exists(IDS_FILE):
    embs = np.load(EMB_FILE)
    ids  = json.load(open(IDS_FILE))
    print(f"Cached embeddings loaded: {embs.shape}")
else:
    videos = sorted(master["video_filename"].unique())
    embs, ids, failed = [], [], []
    for fn in tqdm(videos, desc="extracting keyframes"):
        frames = extract_frames(os.path.join(VIDEO_DIR, fn))
        if frames is None:
            failed.append(fn); continue
        embs.append(encode_frames(frames))
        ids.append(fn)
    embs = np.asarray(embs)
    np.save(EMB_FILE, embs)
    json.dump(ids, open(IDS_FILE, "w"))
    print(f"Extracted {embs.shape}; failed {len(failed)}")
print("embedding array:", embs.shape)
"""))

C.append(code("""\
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X = embs.mean(axis=1)
k_range = range(4, 15)
sils = [silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit(X).labels_) for k in k_range]
best_k = int(k_range[np.argmax(sils)])
print(f"Best k = {best_k} (silhouette={max(sils):.3f})")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(list(k_range), sils, "-o", color="#4c72b0")
ax.set_xlabel("k clusters"); ax.set_ylabel("silhouette"); ax.set_title("Silhouette vs k")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "silhouette.png"), dpi=150); plt.show()

km = KMeans(best_k, n_init=10, random_state=42).fit(X)
cluster_labels = pd.DataFrame({"video_filename": ids, "cluster": km.labels_})
print(cluster_labels["cluster"].value_counts().sort_index().to_string())
"""))

C.append(code("""\
from sklearn.feature_extraction.text import TfidfVectorizer

texts = master.groupby("video_filename")["caption_en"].apply(lambda s: " ".join(s)).reindex(list(ids)).fillna("")
tfidf = TfidfVectorizer(lowercase=True, strip_accents="unicode", max_features=2000)
M = tfidf.fit_transform(texts)
words = np.array(tfidf.get_feature_names_out())

for cl in sorted(cluster_labels["cluster"].unique()):
    sel = cluster_labels["cluster"] == cl
    score = np.asarray(M[sel.values].mean(axis=0)).ravel()
    top = words[np.argsort(score)[-10:][::-1]]
    ex = cluster_labels.loc[sel, "video_filename"].head(5).tolist()
    print(f"\\ncluster {cl} (n={sel.sum()}): {', '.join(top)}")
    print(f"  examples: {ex}")
"""))

C.append(code("""\
# EDIT THIS after reviewing the cluster output above
CLUSTER_NAMES = {i: f"cluster_{i}" for i in range(best_k)}
# Example (fill in real names after seeing word lists):
# CLUSTER_NAMES = {0: "cricket", 1: "nature", 2: "village_life", ...}

cluster_labels["category"] = cluster_labels["cluster"].map(CLUSTER_NAMES).fillna("other")
cluster_labels[["video_filename", "cluster", "category"]].to_csv(
    os.path.join(OUTPUT_DIR, "video_categories.csv"), index=False, encoding="utf-8")
print(cluster_labels["category"].value_counts().to_string())
"""))

C.append(code("""\
try: import umap
except ImportError:
    import subprocess; subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "umap-learn"]); import umap

XY = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(X)
palette = plt.get_cmap("tab20").colors
fig, ax = plt.subplots(figsize=(10, 7))
for i, (cat, sub) in enumerate(cluster_labels.groupby("category")):
    mask = cluster_labels["video_filename"].isin(sub["video_filename"]).values
    ax.scatter(XY[mask, 0], XY[mask, 1], s=8, label=cat, color=palette[i % len(palette)], alpha=0.8)
ax.set_title("UMAP of CLIP video embeddings"); ax.legend(markerscale=4, fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "umap_videos.png"), dpi=150); plt.show()
"""))

# ═══════════════════════════════════════════════════════════════
# SECTION 6 — BILINGUAL CAPTION LINGUISTICS (GPU)
# ═══════════════════════════════════════════════════════════════
C.append(md("## 6. Bilingual caption linguistics (GPU for M-CLIP)"))

C.append(code("""\
def tokens(s):
    return re.findall(r"[A-Za-z]+", s.lower())

en_toks = master["caption_en"].map(tokens)
master["en_n_words"] = en_toks.map(len)
en_vocab = set(t for toks in en_toks for t in toks)
freq = Counter(t for toks in en_toks for t in toks)
freq = pd.Series(freq).sort_values(ascending=False)

print(f"English vocab: {len(en_vocab):,}  |  mean words/caption: {master['en_n_words'].mean():.1f}  |  TTR: {len(en_vocab)/max(freq.sum(),1):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(master["en_n_words"], bins=30, color="#4c72b0"); axes[0].set_title("EN caption length (words)")
top20 = freq.head(20)
axes[1].bar(range(20), top20.values, color="#55a868")
axes[1].set_xticks(range(20)); axes[1].set_xticklabels(top20.index, rotation=60, fontsize=8); axes[1].set_title("Top-20 EN words")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "en_stats.png"), dpi=150); plt.show()

from wordcloud import WordCloud
wc = WordCloud(width=900, height=450, background_color="white", collocations=False).generate(" ".join(master["caption_en"]))
fig, ax = plt.subplots(figsize=(9, 4.5)); ax.imshow(wc); ax.axis("off"); ax.set_title("EN word cloud")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "en_wordcloud.png"), dpi=150); plt.show()
"""))

C.append(code("""\
def deva_chars(s):
    return [c for c in s if not c.isspace()]

ne_chars = master["caption_ne"].map(deva_chars)
char_vocab = Counter(c for seq in ne_chars for c in seq)
ne_words = [w for s in master["caption_ne"] for w in s.split()]
ne_word_freq = Counter(ne_words)
chars_per = master["caption_ne"].map(len)

print(f"NE unique chars: {len(char_vocab)}  |  chars/caption mean: {chars_per.mean():.1f}  |  unique words: {len(ne_word_freq):,}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
tc = char_vocab.most_common(20)
axes[0].bar(range(20), [c for _, c in tc], color="#c44e52"); axes[0].set_xticks(range(20)); axes[0].set_xticklabels([c for c, _ in tc], fontsize=12); axes[0].set_title("Top-20 Devanagari chars")
tw = ne_word_freq.most_common(20)
axes[1].bar(range(20), [c for _, c in tw], color="#8172b2"); axes[1].set_xticks(range(20)); axes[1].set_xticklabels([w for w, _ in tw], rotation=60, fontsize=8); axes[1].set_title("Top-20 NE words")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "ne_stats.png"), dpi=150); plt.show()
"""))

C.append(code("""\
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def intra_video_sim(group):
    vec = TfidfVectorizer(lowercase=True)
    m = vec.fit_transform(group["caption_en"])
    if m.shape[0] < 2: return None
    S = cosine_similarity(m)
    iu = np.triu_indices(S.shape[0], k=1)
    return S[iu].mean()

dv = (master.groupby("video_filename")[["caption_en"]]
          .apply(lambda g: intra_video_sim(g))
          .dropna().rename("mean_intra_sim").reset_index())
templated = dv[dv["mean_intra_sim"] > 0.85]
print(f"Videos measured: {len(dv)}  |  Templated (sim>0.85): {len(templated)}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(dv["mean_intra_sim"], bins=40, color="#55a868")
ax.set_xlabel("mean intra-video caption similarity"); ax.set_ylabel("# videos")
ax.set_title("Caption diversity within a video")
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "caption_diversity.png"), dpi=150); plt.show()
"""))

C.append(code("""\
from multilingual_clip import pt_multilingual_clip
from transformers import AutoTokenizer

MCLIP_MODEL = "M-CLIP/XLM-Roberta-Large-Vit-B-32"
EN_EMB = os.path.join(OUTPUT_DIR, "text_mclip_emb_en.npy")
NE_EMB = os.path.join(OUTPUT_DIR, "text_mclip_emb_ne.npy")

mclip = pt_multilingual_clip.MultilingualCLIP.from_pretrained(MCLIP_MODEL).to(DEVICE)
tokenizer = AutoTokenizer.from_pretrained(MCLIP_MODEL)
mclip.eval()

LINEAR = None
for m in mclip.modules():
    if hasattr(m, "in_features") and hasattr(m, "out_features") and m.in_features == 1024 and m.out_features == 512:
        LINEAR = m; break
print("M-CLIP loaded | projection:", LINEAR is not None)

def encode_texts(texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        batch = list(texts[i:i+bs])
        toks = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
        toks = {k: v.to(DEVICE) for k, v in toks.items()}
        with torch.no_grad():
            e = mclip.transformer(**toks)[0]
            att = toks["attention_mask"]
            p = (e * att.unsqueeze(2)).sum(dim=1) / att.sum(dim=1)[:, None]
            if LINEAR is not None: p = LINEAR(p)
            p = torch.nn.functional.normalize(p, dim=1)
        out.append(p.cpu().numpy())
    return np.vstack(out)

if os.path.exists(EN_EMB) and os.path.exists(NE_EMB):
    emb_en = np.load(EN_EMB); emb_ne = np.load(NE_EMB)
    print("Cached text embeddings loaded")
else:
    emb_en = encode_texts(master["caption_en"].tolist())
    emb_ne = encode_texts(master["caption_ne"].tolist())
    np.save(EN_EMB, emb_en); np.save(NE_EMB, emb_ne)
    print(f"EN {emb_en.shape} / NE {emb_ne.shape} saved")
"""))

C.append(code("""\
pairs = np.einsum("ij,ij->i", emb_en, emb_ne)
master["mclip_sim_en_ne"] = pairs
print(f"EN-NE alignment: mean={pairs.mean():.3f}  median={np.median(pairs):.3f}  p5={np.percentile(pairs,5):.3f}")

low = master[master["mclip_sim_en_ne"] < np.percentile(pairs, 5)]
print(f"\\nCandidate mistranslations (bottom 5%): {len(low)}")
if len(low): print(low[["video_filename","caption_en","caption_ne","mclip_sim_en_ne"]].head(5).to_string())

master[["video_filename","caption_en","caption_ne","mclip_sim_en_ne"]].to_csv(
    os.path.join(OUTPUT_DIR, "alignment_report.csv"), index=False, encoding="utf-8")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(pairs, bins=50, color="#4c72b0")
ax.axvline(pairs.mean(), color="red", ls="--", label=f"mean={pairs.mean():.2f}")
ax.set_xlabel("EN-NE cosine (M-CLIP)"); ax.set_ylabel("# pairs"); ax.set_title("Cross-lingual alignment"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "alignment.png"), dpi=150); plt.show()
"""))

# ═══════════════════════════════════════════════════════════════
# SECTION 7 — MODALITY GAP & ZERO-SHOT RETRIEVAL (GPU)
# ═══════════════════════════════════════════════════════════════
C.append(md("## 7. Modality gap & zero-shot retrieval baseline (GPU)"))

C.append(code("""\
EMB_FILE = os.path.join(OUTPUT_DIR, "video_keyframe_clip_emb.npy")
IDS_FILE = os.path.join(OUTPUT_DIR, "video_embed_ids.json")

frame_embs = np.load(EMB_FILE)
emb_ids = np.asarray(json.load(open(IDS_FILE)))

master = master[master["video_filename"].isin(emb_ids)].reset_index(drop=True)
lookup = {v: i for i, v in enumerate(emb_ids)}
vid_idx = np.array([lookup[v] for v in master["video_filename"]])
video_emb = frame_embs[vid_idx].mean(axis=1)
video_emb = video_emb / np.linalg.norm(video_emb, axis=1, keepdims=True)

uniq_vids = np.unique(vid_idx)
gal_mean = frame_embs[uniq_vids].mean(axis=1)
gal_max  = frame_embs[uniq_vids].max(axis=1)
vid_pos  = np.searchsorted(uniq_vids, vid_idx)

c_video = video_emb.mean(axis=0); c_text = emb_en.mean(axis=0)
gap = np.arccos(np.clip(np.dot(c_video/np.linalg.norm(c_video), c_text/np.linalg.norm(c_text)), -1, 1))
print(f"MODALITY GAP: {np.degrees(gap):.1f} deg")

inter = 1 - np.einsum("ij,ij->i", video_emb[::7][:3000], emb_en[::7][:3000])
rng = np.random.default_rng(1)
intra = 1 - np.einsum("ij,ij->i", emb_en[rng.integers(0, len(emb_en), 500)], emb_en[rng.integers(0, len(emb_en), 500)])
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(inter, bins=50, alpha=0.7, label="video-text (inter)", color="#c44e52")
ax.hist(intra, bins=50, alpha=0.7, label="text-text (intra)", color="#4c72b0")
ax.set_xlabel("cosine distance"); ax.set_title("Modality gap"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "modality_gap.png"), dpi=150); plt.show()

json.dump({"centroid_angle_deg": float(np.degrees(gap))}, open(os.path.join(OUTPUT_DIR, "modality_gap.json"), "w"), indent=2)
"""))

C.append(code("""\
def recall_at_k(scores, rel, k):
    top = np.argsort(-scores)[:k]
    return 1 if any(rel[top]) else 0

def mean_avg_precision(scores, rel):
    order = np.argsort(-scores); hits = 0; ap = 0.0; nrel = int(rel.sum())
    if nrel == 0: return 0.0
    for rank, idx in enumerate(order, 1):
        if rel[idx]: hits += 1; ap += hits / rank
    return ap / nrel

def eval_retrieval(gallery, queries, relevant, k_list=(1,5,10)):
    G = gallery / np.linalg.norm(gallery, axis=1, keepdims=True)
    Q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    S = Q @ G.T
    res = {k: [] for k in k_list}; maps = []
    for i in range(len(queries)):
        rel = np.zeros(G.shape[0], dtype=bool); rel[relevant[i]] = True
        for k in k_list: res[k].append(recall_at_k(S[i], rel, k))
        maps.append(mean_avg_precision(S[i], rel))
    return {f"R@{k}": float(np.mean(v)) for k, v in res.items()} | {"mAP": float(np.mean(maps))}

# t2v
rows = []
for lang, emb, name in (("en", emb_en, "EN"), ("ne", emb_ne, "NE")):
    for pool, gal in (("mean", gal_mean), ("max", gal_max)):
        relevant = [[vp] for vp in vid_pos]
        r = eval_retrieval(gal, emb, relevant)
        rows.append({"task": "t2v", "language": name, "pooling": pool, **r})
        print(f"t2v | {name} {pool:4s} | " + " | ".join(f"R@{k}={r[f'R@{k}']:.4f}" for k in [1,5,10]) + f" | mAP={r['mAP']:.4f}")

results = pd.DataFrame(rows)
"""))

C.append(code("""\
# v2t
for lang, emb, name in (("en", emb_en, "EN"), ("ne", emb_ne, "NE")):
    rel_by_video = {}
    for i, vp in enumerate(vid_pos):
        rel_by_video.setdefault(int(vp), []).append(i)
    relevant = [rel_by_video.get(int(vp), []) for vp in np.unique(vid_pos)]
    r = eval_retrieval(emb, gal_mean, relevant)
    rows.append({"task": "v2t", "language": name, "pooling": "mean", **r})
    print(f"v2t | {name}      | " + " | ".join(f"R@{k}={r[f'R@{k}']:.4f}" for k in [1,5,10]) + f" | mAP={r['mAP']:.4f}")

results = pd.DataFrame(rows)
results.to_csv(os.path.join(OUTPUT_DIR, "retrieval_results.csv"), index=False, encoding="utf-8")
print("\\nSaved retrieval_results.csv")
"""))

C.append(code("""\
fig, ax = plt.subplots(figsize=(7, 4.5))
for _, r in results[results["pooling"]=="mean"].iterrows():
    ax.plot([1,5,10], [r[f"R@{k}"] for k in [1,5,10]], marker="o", label=f"{r['task'].upper()} {r['language']}")
ax.set_xlabel("k"); ax.set_ylabel("Recall@k"); ax.set_title("Zero-shot retrieval floor"); ax.legend()
plt.tight_layout(); plt.savefig(os.path.join(FIG_DIR, "recall.png"), dpi=150); plt.show()
"""))

# ═══════════════════════════════════════════════════════════════
# SECTION 8 — SUMMARY
# ═══════════════════════════════════════════════════════════════
C.append(md("""\
## 8. Summary

**Files saved to** `OUTPUT_DIR`:
| File | Description |
|------|-------------|
| `master_dataset.csv` | 4,246 bilingual pairs (video, ord, en, ne) |
| `video_master.csv` | per-video counts + flags |
| `quality_report.json` | paper-ready coverage numbers |
| `video_metadata.csv` | duration, resolution, FPS per video |
| `video_categories.csv` | cluster → category label per video |
| `split_ids.csv` | source-level train/val split |
| `near_duplicates.csv` | perceptual hash near-duplicate pairs |
| `alignment_report.csv` | per-pair M-CLIP EN-NE similarity |
| `retrieval_results.csv` | R@1/5/10 + mAP for all cells |
| `modality_gap.json` | video-text centroid angle |
| `figures/` | all PNG figures |

These numbers and figures go directly into the paper's Dataset & Analysis
section.
"""))

# ═══════════════════════════════════════════════════════════════
# WRITE
# ═══════════════════════════════════════════════════════════════
nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10"},
}

# syntax check
for i, c in enumerate(C):
    if c.cell_type != "code":
        continue
    src = c["source"]
    stripped = "\n".join(l for l in src.splitlines() if not l.strip().startswith(("%", "!")))
    try:
        compile(stripped, f"cell{i}", "exec")
    except SyntaxError as e:
        print(f"SYNTAX ERROR cell {i}: {e}")
        raise

nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(C)} cells)")
