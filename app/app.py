"""
🏔️ हिमाल-VRS — Nepali Video Retrieval System
Gradio app for Hugging Face Spaces (ZeroGPU compatible)

Features:
  - Semantic video search (X-CLIP + M-CLIP + FAISS)
  - YouTube temporal search
  - Benchmark evaluation (MRR, NDCG)
  - V2T zero-shot video description
  - Rocchio relevance feedback
"""

import os
import sys
import re
import uuid
import pickle
import shutil
import logging
import csv
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import pandas as pd
import torch
import gradio as gr

# ZeroGPU support — import 'spaces' only when running on HF
try:
    import spaces
    ON_HF_SPACES = True
except ImportError:
    ON_HF_SPACES = False
    # Local fallback: create a no-op decorator
    class _spaces_stub:
        @staticmethod
        def GPU(duration=60):
            def decorator(fn):
                return fn
            return decorator
    spaces = _spaces_stub()

# ── Logging ──────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
logger = logging.getLogger("himaal-vrs")

# ── Paths ────────────────────────────────────────────────────────────
APP_DIR = Path(__file__).resolve().parent
INDEX_DIR = APP_DIR / "faiss_index"
INDEX_PATH = INDEX_DIR / "video.index"
META_PATH = INDEX_DIR / "metadata.pkl"
CSV_PATH = APP_DIR / "new.csv"
TEMP_DIR = APP_DIR / "temp_youtube"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

WEIGHTS_REPO = "darwinacharya/himaal-vrs-model"
WEIGHTS_FILE = "xclip_mclip_best_synchronized.pth"

# ── Download model weights from HF Hub ──────────────────────────────
def download_weights() -> str:
    """Download model weights from HF Hub if not already cached."""
    from huggingface_hub import hf_hub_download
    logger.info(f"Downloading weights from {WEIGHTS_REPO}/{WEIGHTS_FILE} ...")
    path = hf_hub_download(
        repo_id=WEIGHTS_REPO,
        filename=WEIGHTS_FILE,
        cache_dir=str(APP_DIR / ".cache"),
    )
    logger.info(f"Weights at: {path}")
    return path


# ── Global state ─────────────────────────────────────────────────────
xclip_model = None
faiss_index = None
metadata_list = []
v2t_cache = {"texts": [], "embeddings": None}
sessions = {}  # session_id -> { queries: { text: { relevant: [], non_relevant: [] } } }


def load_everything():
    """Load model, FAISS index, and metadata. Called once at startup."""
    global xclip_model, faiss_index, metadata_list

    # 1. Model
    from xclip_model import DeployableXCLIPModel
    weights_path = download_weights()
    logger.info("Loading X-CLIP model on CPU ...")
    xclip_model = DeployableXCLIPModel(weights_path=weights_path, device="cpu")
    logger.info("✅ Model loaded on CPU")

    # 2. FAISS index + metadata
    if INDEX_PATH.exists() and META_PATH.exists():
        faiss_index = faiss.read_index(str(INDEX_PATH))
        with open(META_PATH, "rb") as f:
            metadata_list = pickle.load(f)
        logger.info(f"✅ FAISS index loaded: {len(metadata_list)} videos")
    else:
        logger.warning("⚠️  FAISS index or metadata not found!")


# Run on import (at Space startup time — runs on CPU, which is fine)
load_everything()


# ══════════════════════════════════════════════════════════════════════
#  CORE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════

def _encode_text(text):
    """Encode text to normalized CLIP embedding (numpy float32)."""
    return xclip_model.encode_text(text).astype("float32")


def _find_vec_by_id(vid_id: str):
    """Reconstruct and normalize the FAISS vector for a given video_id."""
    for idx, meta in enumerate(metadata_list):
        if meta.get("video_id") == vid_id:
            vec = faiss_index.reconstruct(idx)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            return vec.reshape(1, -1).astype("float32")
    return None


def _apply_rocchio(q_vec, rel_vecs, nrel_vecs, alpha=1.0, beta=0.8, gamma=0.25):
    """Rocchio query modification."""
    modified = alpha * q_vec
    if rel_vecs:
        modified += beta * np.mean(np.vstack(rel_vecs), axis=0, keepdims=True)
    if nrel_vecs:
        modified -= gamma * np.mean(np.vstack(nrel_vecs), axis=0, keepdims=True)
    norm = np.linalg.norm(modified)
    return (modified / norm).astype("float32") if norm > 0 else q_vec


def _get_video_embedding(video_path: Path):
    """Extract embedding from a video file using X-CLIP."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None

    indices = np.linspace(0, total - 1, 8).astype(int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    cap.release()

    if len(frames) != 8:
        return None
    return xclip_model.encode_video_from_frames(frames).astype("float32")


# ══════════════════════════════════════════════════════════════════════
#  GPU-DECORATED FUNCTIONS (required for ZeroGPU)
# ══════════════════════════════════════════════════════════════════════

def search_videos(query_text: str, top_k: int, session_id: str):
    """
    Semantic video search with Rocchio relevance feedback.
    Runs on CPU (fast, instant, and uses 0s of ZeroGPU quota).
    """
    if faiss_index is None:
        return "⚠️ Search index not loaded yet. Please wait.", session_id

    if not query_text.strip():
        return "Please enter a search query.", session_id

    # Session management
    if not session_id:
        session_id = str(uuid.uuid4())
    if session_id not in sessions:
        sessions[session_id] = {"queries": {}}

    session = sessions[session_id]
    q_key = query_text.strip().lower()
    if q_key not in session["queries"]:
        session["queries"][q_key] = {"relevant": [], "non_relevant": []}
    q_state = session["queries"][q_key]

    # Encode text query (runs on CPU in <0.2s)
    query_vec = _encode_text(query_text)

    # Rocchio feedback
    rel_vecs = [v for vid in q_state["relevant"] if (v := _find_vec_by_id(vid)) is not None]
    nrel_vecs = [v for vid in q_state["non_relevant"] if (v := _find_vec_by_id(vid)) is not None]
    if rel_vecs or nrel_vecs:
        query_vec = _apply_rocchio(query_vec, rel_vecs, nrel_vecs)
        logger.info(f"Rocchio: +{len(rel_vecs)} rel, -{len(nrel_vecs)} nrel")

    # Search
    k = min(int(top_k), len(metadata_list))
    scores, indices = faiss_index.search(query_vec, k)

    # Build HTML result cards
    html_parts = [
        '<div style="display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr)); gap:16px; padding:8px;">'
    ]

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        meta = metadata_list[idx]
        vid_id = meta.get("video_id", "")
        video_url = meta.get("video_path", "")
        caption_ne = meta.get("caption_ne", "")
        caption_en = meta.get("caption_en", "")
        is_rel = vid_id in q_state["relevant"]
        is_nrel = vid_id in q_state["non_relevant"]

        badge = ""
        if is_rel:
            badge = '<span style="color:#22c55e;font-weight:bold;">👍 Relevant</span>'
        elif is_nrel:
            badge = '<span style="color:#ef4444;font-weight:bold;">👎 Not Relevant</span>'

        html_parts.append(f'''
        <div style="background:rgba(255,255,255,0.08); border-radius:12px; overflow:hidden; border:1px solid rgba(255,255,255,0.15);">
            <video controls preload="metadata" style="width:100%; aspect-ratio:16/9; background:#000;">
                <source src="{video_url}" type="video/mp4">
            </video>
            <div style="padding:12px;">
                <div style="font-size:0.85em; color:#a78bfa; margin-bottom:4px;">
                    {vid_id} · Score: {score:.4f} {badge}
                </div>
                <div style="font-size:0.95em;">{caption_ne}</div>
                {"<div style='font-size:0.8em;color:#9ca3af;margin-top:4px;'>" + caption_en + "</div>" if caption_en else ""}
            </div>
        </div>
        ''')

    html_parts.append("</div>")

    feedback_note = ""
    if rel_vecs or nrel_vecs:
        feedback_note = f"<p style='color:#a78bfa;'>🔄 Rocchio applied: {len(rel_vecs)} relevant, {len(nrel_vecs)} non-relevant</p>"

    result_html = f"""
    <div style="margin-bottom:8px;">
        <strong>Found {k} results for:</strong> <em>{query_text}</em>
        {feedback_note}
    </div>
    {''.join(html_parts)}
    """

    return result_html, session_id


@spaces.GPU(duration=5)
def zero_gpu_keepalive():
    """Satisfies Hugging Face ZeroGPU startup scanner."""
    return "OK"


YT_CACHE_DIR = TEMP_DIR / "yt_cache"
YT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
YT_CACHE_MAX = 6          # max cached videos across all users
yt_cache = {}             # (session_id, key) -> {"dir", "video", "emb", "meta"}
 
 
def _yt_drop(cache_key):
    entry = yt_cache.pop(cache_key, None)
    if entry:
        shutil.rmtree(entry["dir"], ignore_errors=True)
 
 
def _yt_drop_session(sid, prefix=None):
    for k in [k for k in yt_cache if k[0] == sid and (prefix is None or k[1].startswith(prefix))]:
        _yt_drop(k)
 
 
def clear_youtube_video(request: gr.Request = None):
    """Runs when the user removes the uploaded video: forget it and reset the results."""
    sid = request.session_hash if request else "local"
    _yt_drop_session(sid, "up:")
    return "", None, -1
 
 
def youtube_search(url: str, query_text: str, uploaded_video=None, request: gr.Request = None):
    """
    Search within a video for a specific moment (YouTube URL or uploaded file).
    The first search processes the video; later searches on the same video reuse it.
    Returns: (results markdown, video path for the player, start second of best match).
    """
    from youtube_utils import (
        download_youtube_video, copy_uploaded_video, split_video, YouTubeBlockedError,
    )
 
    keep = gr.update()  # "leave the player as it is"
    url = (url or "").strip()
    query_text = (query_text or "").strip()
 
    if not query_text:
        return "Please describe the moment you are looking for.", keep, -1
    if not url and not uploaded_video:
        return "Please paste a YouTube URL or upload a video file.", keep, -1
 
    sid = request.session_hash if request else "local"
    if uploaded_video:
        src = Path(uploaded_video)
        key = f"up:{src.name}:{src.stat().st_size}"
    else:
        key = f"yt:{url}"
    ck = (sid, key)
 
    work_dir = None
    try:
        entry = yt_cache.get(ck)
        was_cached = entry is not None
 
        if entry is None:
            if uploaded_video:
                _yt_drop_session(sid, "up:")   # a new upload replaces the previous one
 
            work_dir = YT_CACHE_DIR / str(uuid.uuid4())
            if uploaded_video:
                video_path = copy_uploaded_video(uploaded_video, work_dir)
            else:
                video_path = download_youtube_video(url, work_dir)
 
            chunks = split_video(video_path, work_dir / "chunks", chunk_duration=10)
 
            embs, meta = [], []
            for chunk_path in chunks:
                emb = _get_video_embedding(chunk_path)
                if emb is None:
                    continue
                norm = np.linalg.norm(emb)
                emb = emb / norm if norm > 0 else emb
                embs.append(emb.reshape(-1))
 
                parts = chunk_path.stem.split("_chunk_")
                time_parts = parts[1].split("_") if len(parts) > 1 else ["0", "10"]
                start_sec = int(time_parts[0]) if time_parts[0].isdigit() else 0
                end_sec = int(time_parts[1]) if len(time_parts) > 1 and time_parts[1].isdigit() else start_sec + 10
                meta.append({"start": start_sec, "end": end_sec})
 
            shutil.rmtree(work_dir / "chunks", ignore_errors=True)  # chunks are no longer needed
            if not embs:
                shutil.rmtree(work_dir, ignore_errors=True)
                return "❌ Could not encode any video chunks.", keep, -1
 
            entry = {"dir": work_dir, "video": video_path, "emb": np.vstack(embs), "meta": meta}
            yt_cache[ck] = entry
            work_dir = None  # now owned by the cache
            while len(yt_cache) > YT_CACHE_MAX:
                _yt_drop(next(iter(yt_cache)))
        else:
            yt_cache[ck] = yt_cache.pop(ck)  # mark as most recently used
 
        # Encode the query and rank the cached chunks
        text_vec = _encode_text(query_text).reshape(-1)
        text_norm = np.linalg.norm(text_vec)
        if text_norm > 0:
            text_vec = text_vec / text_norm
        scores = entry["emb"] @ text_vec
        top_indices = np.argsort(scores)[::-1][:3]
 
        best_start = entry["meta"][top_indices[0]]["start"]
        lines = [f"## 🎯 Best matches\n**Query:** {query_text}\n"]
        for rank, i in enumerate(top_indices, 1):
            m, s = entry["meta"][i], scores[i]
            lines.append(
                f"**#{rank}** ⏱️ **{m['start']//60:02d}:{m['start']%60:02d} – "
                f"{m['end']//60:02d}:{m['end']%60:02d}**  ·  Score: {s:.4f}"
            )
        lines.append(f"\n▶️ Playing the best match from **{best_start//60:02d}:{best_start%60:02d}**.")
        lines.append(
            f"*{len(entry['meta'])} chunks" + (" · video already processed, so this search was instant." if was_cached else ".") + "*"
        )
        return "\n\n".join(lines), str(entry["video"]), float(best_start)
 
    except YouTubeBlockedError as e:
        logger.warning(f"YouTube blocked: {e}")
        return (
            "### ⚠️ YouTube blocked this server\n\n"
            "YouTube treats Hugging Face servers as bots, so the download was refused.\n\n"
            "**Fix it right now:** download the video on your computer and drop the file into "
            "**Or upload a video file**, then search again."
        ), keep, -1
    except Exception as e:
        logger.error(f"Video search error: {e}", exc_info=True)
        return f"❌ Error: {str(e)}", keep, -1
    finally:
        if work_dir is not None:  # processing failed before the cache took ownership
            shutil.rmtree(work_dir, ignore_errors=True)


def run_benchmark():
    """Run MRR/NDCG benchmark against ground truth CSV (runs on CPU, 0s GPU quota)."""
    if faiss_index is None:
        return "⚠️ Index not loaded."

    if not CSV_PATH.exists():
        return "⚠️ new.csv not found."

    try:
        df = pd.read_csv(CSV_PATH)

        # Filename → index mapping
        fname_to_idx = {}
        for idx, meta in enumerate(metadata_list):
            fname_to_idx[Path(meta["video_path"]).name] = idx

        queries, rows = [], []
        for _, row in df.iterrows():
            target_fname = Path(row["video_path"]).name
            if target_fname in fname_to_idx and row.get("caption_ne"):
                queries.append(row["caption_ne"])
                rows.append(row)

        if not queries:
            return "⚠️ No matching videos found in index."

        logger.info(f"Benchmark: encoding {len(queries)} queries ...")
        batch_size = 32
        all_vecs = []
        for i in range(0, len(queries), batch_size):
            all_vecs.append(_encode_text(queries[i:i+batch_size]))
        query_vecs = np.vstack(all_vecs)

        # Search
        _, indices_matrix = faiss_index.search(query_vecs, len(metadata_list))

        total_rr, total_ndcg = 0.0, 0.0
        n = len(queries)
        detail_rows = []

        for i in range(n):
            target_fname = Path(rows[i]["video_path"]).name
            target_idx = fname_to_idx[target_fname]

            rank = -1
            for r, found_idx in enumerate(indices_matrix[i]):
                if found_idx == target_idx:
                    rank = r + 1
                    break

            rr = 1.0 / rank if rank > 0 else 0.0
            ndcg = 1.0 / np.log2(rank + 1) if rank > 0 else 0.0
            total_rr += rr
            total_ndcg += ndcg

            if i < 15:
                detail_rows.append(f"| {queries[i][:35]}{'…' if len(queries[i])>35 else ''} | {target_fname} | {rank} | {rr:.4f} |")

        mrr = total_rr / n
        avg_ndcg = total_ndcg / n

        result = f"""## 📊 Benchmark Results

| Metric | Value |
|--------|-------|
| **Samples** | {n} |
| **MRR** | {mrr:.4f} |
| **Avg NDCG** | {avg_ndcg:.4f} |

### Sample Details (first 15)

| Query | Target | Rank | RR |
|-------|--------|------|-----|
{chr(10).join(detail_rows)}
"""

        return result

    except Exception as e:
        logger.error(f"Benchmark error: {e}", exc_info=True)
        return f"❌ Error: {str(e)}"


def describe_video(video_id: str):
    """V2T: Find the most semantically similar caption for a video (runs on CPU, 0s GPU quota)."""
    global v2t_cache

    vec = _find_vec_by_id(video_id)
    if vec is None:
        return f"❌ Video ID '{video_id}' not found in index."

    # Build caption pool if not cached
    if not v2t_cache["texts"]:
        if CSV_PATH.exists():
            with open(CSV_PATH, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                v2t_cache["texts"] = [r["caption_ne"] for r in reader if r.get("caption_ne")]

        if v2t_cache["texts"]:
            logger.info(f"Encoding V2T pool ({len(v2t_cache['texts'])} captions) ...")
            batch_size = 128
            all_embs = []
            for i in range(0, len(v2t_cache["texts"]), batch_size):
                all_embs.append(_encode_text(v2t_cache["texts"][i:i+batch_size]))
            pool = np.vstack(all_embs)
            norms = np.linalg.norm(pool, axis=1, keepdims=True)
            v2t_cache["embeddings"] = pool / (norms + 1e-8)

    if not v2t_cache["texts"]:
        return f"Video: {video_id} (no caption pool available)"

    # Cosine similarity
    v_norm = vec / (np.linalg.norm(vec) + 1e-8)
    sims = np.dot(v_norm, v2t_cache["embeddings"].T).flatten()
    best_idx = int(np.argmax(sims))

    return f"**Generated Caption:** {v2t_cache['texts'][best_idx]}\n\n**Confidence:** {sims[best_idx]:.4f}"


def submit_feedback(video_id: str, is_relevant: bool, query_text: str, session_id: str):
    """Toggle relevance feedback for Rocchio."""
    if not session_id or session_id not in sessions:
        return "⚠️ No active session. Run a search first."
    if not query_text.strip():
        return "⚠️ Enter the query text this feedback is for."






    q_key = query_text.strip().lower()
    session = sessions[session_id]
    if q_key not in session["queries"]:
        session["queries"][q_key] = {"relevant": [], "non_relevant": []}

    state = session["queries"][q_key]


    # Remove from both lists first (toggle)
    if video_id in state["relevant"]:
        state["relevant"].remove(video_id)
    if video_id in state["non_relevant"]:
        state["non_relevant"].remove(video_id)

    # Add to correct list
    if is_relevant:
        state["relevant"].append(video_id)
    else:
        state["non_relevant"].append(video_id)

    label = "relevant" if is_relevant else "non-relevant"
    return (
        f"✅ **{video_id}** marked as **{label}** for query *\"{query_text}\"*\n\n"
        f"Relevant: {len(state['relevant'])} · Non-relevant: {len(state['non_relevant'])}\n\n"
        f"*Re-run the same search to see Rocchio-adjusted results.*"

    )




# ══════════════════════════════════════════════════════════════════════
#  DESIGN SYSTEM
#  Warm editorial: cream paper, ivory sheets, terracotta and sage accents.
#  Theme tokens style Gradio's own components; CSS handles composition.
# ══════════════════════════════════════════════════════════════════════

CREAM = "#F5F1E8"        # page
IVORY = "#FFFCF5"        # primary surface
BEIGE = "#EBE5D9"        # secondary surface
CHARCOAL = "#252820"     # primary text
GREY = "#64635A"         # secondary text
CLAY = "#A36F50"         # accent: rules, focus, indicators
CLAY_DEEP = "#8A583C"    # accent: filled buttons and links
CLAY_DARK = "#73472F"    # accent: hover
SAGE_DEEP = "#565F4B"    # secondary accent
LINE = "#DED8CC"         # hairlines
LINE_STRONG = "#C9C1B0"  # input outlines

TERRACOTTA_HUE = gr.themes.Color(
    c50="#FBF5F0", c100="#F4E6DC", c200="#E8CDBB", c300="#D6AB91", c400="#BE8A6C",
    c500="#A36F50", c600="#8A583C", c700="#73472F", c800="#5A3825", c900="#43291B",
    c950="#2A1A11", name="terracotta",
)
SAGE_HUE = gr.themes.Color(
    c50="#F4F5F0", c100="#E6E9DF", c200="#D0D5C5", c300="#B1B9A2", c400="#949D85",
    c500="#78816C", c600="#656E59", c700="#565F4B", c800="#3F4637", c900="#2F3429",
    c950="#1D2019", name="sage",
)
PAPER_HUE = gr.themes.Color(
    c50="#FFFCF5", c100="#F5F1E8", c200="#EBE5D9", c300="#DED8CC", c400="#B5AE9F",
    c500="#8A877C", c600="#64635A", c700="#4A4B41", c800="#33362D", c900="#252820",
    c950="#181A15", name="paper",
)


def _build_theme():
    """One light theme. Dark-mode tokens mirror the light ones so it never flips."""
    theme = gr.themes.Base(
        primary_hue=TERRACOTTA_HUE,
        secondary_hue=SAGE_HUE,
        neutral_hue=PAPER_HUE,
        radius_size=gr.themes.sizes.radius_sm,
        font=[
            gr.themes.GoogleFont("Manrope", weights=(400, 500, 600, 700)),
            gr.themes.GoogleFont("Noto Sans Devanagari", weights=(400, 500, 600)),
            gr.themes.GoogleFont("Instrument Serif", weights=(400,)),
            gr.themes.GoogleFont("Noto Serif Devanagari", weights=(400, 500)),
            "system-ui",
            "sans-serif",
        ],
        font_mono=["ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
    )

    tokens = dict(
        body_background_fill=CREAM,
        body_text_color=CHARCOAL,
        body_text_color_subdued=GREY,
        background_fill_primary=IVORY,
        background_fill_secondary=CREAM,
        border_color_primary=LINE,
        border_color_accent=CLAY,
        border_color_accent_subdued=LINE_STRONG,
        color_accent=CLAY,
        color_accent_soft=BEIGE,
        link_text_color=CLAY_DEEP,
        link_text_color_hover=CLAY_DARK,
        link_text_color_active=CLAY_DARK,
        link_text_color_visited=CLAY_DEEP,
        code_background_fill=BEIGE,
        # Blocks: flat by default, surfaces are decided by layout
        block_background_fill="transparent",
        block_border_width="0px",
        block_border_color=LINE,
        block_shadow="none",
        block_padding="0px",
        block_label_background_fill=IVORY,
        block_label_text_color=CHARCOAL,
        block_label_border_color=LINE,
        block_label_text_weight="600",
        block_title_background_fill="transparent",
        block_title_border_width="0px",
        block_title_text_color=CHARCOAL,
        block_title_text_weight="600",
        block_title_text_size="14px",
        block_info_text_color=GREY,
        panel_background_fill="transparent",
        panel_border_width="0px",
        layout_gap="20px",
        # Fields
        input_background_fill=IVORY,
        input_background_fill_focus=IVORY,
        input_background_fill_hover=IVORY,
        input_border_width="1px",
        input_border_color=LINE_STRONG,
        input_border_color_hover=CLAY,
        input_border_color_focus=CLAY,
        input_placeholder_color="#747269",
        input_shadow="none",
        input_shadow_focus="0 0 0 3px rgba(163, 111, 80, 0.22)",
        input_padding="11px 13px",
        input_radius="6px",
        input_text_size="16px",
        # Buttons
        button_border_width="1px",
        button_primary_background_fill=CLAY_DEEP,
        button_primary_background_fill_hover=CLAY_DARK,
        button_primary_border_color=CLAY_DEEP,
        button_primary_border_color_hover=CLAY_DARK,
        button_primary_text_color=IVORY,
        button_primary_text_color_hover=IVORY,
        button_primary_shadow="none",
        button_primary_shadow_hover="none",
        button_primary_shadow_active="none",
        button_secondary_background_fill=IVORY,
        button_secondary_background_fill_hover=BEIGE,
        button_secondary_border_color=LINE_STRONG,
        button_secondary_border_color_hover=CLAY,
        button_secondary_text_color=CHARCOAL,
        button_secondary_text_color_hover=CHARCOAL,
        button_secondary_shadow="none",
        button_secondary_shadow_hover="none",
        button_secondary_shadow_active="none",
        button_large_radius="6px",
        button_medium_radius="6px",
        button_large_text_size="15px",
        button_large_text_weight="600",
        button_large_padding="12px 24px",
        # Selection controls
        checkbox_background_color=IVORY,
        checkbox_background_color_selected=CLAY_DEEP,
        checkbox_border_color=LINE_STRONG,
        checkbox_border_color_focus=CLAY,
        checkbox_border_color_selected=CLAY_DEEP,
        checkbox_label_background_fill=IVORY,
        checkbox_label_background_fill_hover=CREAM,
        checkbox_label_background_fill_selected=IVORY,
        checkbox_label_border_color=LINE_STRONG,
        checkbox_label_border_color_selected=CLAY_DEEP,
        checkbox_label_border_width="1px",
        checkbox_label_text_color=CHARCOAL,
        checkbox_label_text_color_selected=CHARCOAL,
        checkbox_label_shadow="none",
        slider_color=CLAY,
        loader_color=CLAY,
        # Tables
        table_border_color=LINE,
        table_even_background_fill=IVORY,
        table_odd_background_fill=IVORY,
        table_text_color=CHARCOAL,
        table_row_focus=BEIGE,
        # Errors and toasts
        error_background_fill="#F8ECE6",
        error_border_color="#D9A895",
        error_text_color="#7E2F1F",
        error_icon_color="#9A3F2A",
        # Gradio 4.x name for the button shadows set above
        button_shadow="none",
        button_shadow_hover="none",
        button_shadow_active="none",
        shadow_drop="none",
        shadow_drop_lg="0 8px 24px rgba(37, 40, 32, 0.10)",
    )
    # Theme setting names differ between Gradio releases, and theme.set() raises
    # on any name it does not know. Pass only what the installed version accepts.
    import inspect

    accepted = inspect.signature(theme.set).parameters
    tokens.update({f"{name}_dark": value for name, value in list(tokens.items())})
    return theme.set(**{k: v for k, v in tokens.items() if k in accepted})


THEME = _build_theme()

CUSTOM_CSS = """
/* ── Design tokens ───────────────────────────────────────────────── */
:root {
    --hv-cream: #F5F1E8;
    --hv-ivory: #FFFCF5;
    --hv-beige: #EBE5D9;
    --hv-ink: #252820;
    --hv-grey: #64635A;
    --hv-clay: #A36F50;
    --hv-clay-deep: #8A583C;
    --hv-sage: #78816C;
    --hv-sage-deep: #565F4B;
    --hv-brick: #94402C;
    --hv-line: #DED8CC;
    --hv-serif: 'Instrument Serif', 'Noto Serif Devanagari', Georgia, serif;
    --hv-sans: 'Manrope', 'Noto Sans Devanagari', system-ui, sans-serif;
    --hv-radius: 6px;
    --hv-radius-lg: 10px;
    color-scheme: light;
}

/* ── Page ────────────────────────────────────────────────────────── */
.gradio-container {
    width: 100% !important;
    max-width: 1220px !important;
    margin: 0 auto !important;
    /* Fluid instead of media queries, see the note under "Responsive" */
    padding: 0 clamp(0px, calc(100vw - 640px), 40px) !important;
    font-family: var(--hv-sans) !important;
    font-size: 15px;
    line-height: 1.6;
}
/* .app is Gradio's padded page wrapper in both 5.x and 6.x */
.gradio-container .app {
    padding-left: clamp(16px, 4vw, 32px) !important;
    padding-right: clamp(16px, 4vw, 32px) !important;
}
/* On Gradio 4.x the container itself is .app */
.gradio-container.app {
    padding-left: clamp(16px, 4vw, 40px) !important;
    padding-right: clamp(16px, 4vw, 40px) !important;
}
footer { display: none !important; }
.gradio-container .form {
    background: transparent;
    border: none;
    box-shadow: none;
    gap: 18px;
}

/* ── Masthead ────────────────────────────────────────────────────── */
.hv-masthead { padding: 34px 0 0; }
.hv-masthead-row {
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 14px 48px;
}
.gradio-container .hv-masthead h1 {
    margin: 0;
    font-family: var(--hv-serif);
    font-size: clamp(2.3rem, 4.6vw, 3.1rem);
    font-weight: 400;
    line-height: 1.15;
    color: var(--hv-ink);
}
.gradio-container .hv-masthead p {
    max-width: 50ch;
    margin: 0 0 6px;
    color: var(--hv-grey);
}
.gradio-container .hv-masthead ul {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 0;
    margin: 18px 0 0;
    padding: 0;
    list-style: none;
}
.gradio-container .hv-masthead li {
    margin: 0 14px 0 0;
    padding: 0 14px 0 0;
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--hv-sage-deep);
    border-right: 1px solid var(--hv-line);
}
.gradio-container .hv-masthead li:last-child { border-right: none; }
.hv-ridge { display: block; width: 100%; height: 34px; margin-top: 10px; }

/* ── Navigation ──────────────────────────────────────────────────── */
/* Gradio measures a hidden copy of the tab buttons to decide what overflows,
   so sizing rules target both copies. */
.hv-tabs button[role="tab"],
.hv-tabs [aria-hidden="true"] button {
    padding: 10px 14px 12px !important;
    font-size: 0.95rem !important;
    font-weight: 600;
}
.hv-tabs [role="tablist"] { width: calc(100% + 14px); margin-left: -14px; }
.hv-tabs button[role="tab"] {
    color: var(--hv-grey);
    background: transparent !important;
    border-radius: 0 !important;
    transition: color .15s ease;
}
.hv-tabs button[role="tab"]:hover { color: var(--hv-ink); }
.hv-tabs button[role="tab"][aria-selected="true"] { color: var(--hv-ink); }
.hv-tabs button[role="tab"][aria-selected="true"]::after { background-color: var(--hv-clay) !important; }
.hv-tabs [role="tabpanel"] { padding: 28px 0 0 !important; border: none !important; }
/* Gradio 4.x draws boxed tabs; .tab-nav exists only there */
.hv-tabs .tab-nav { border-bottom: 1px solid var(--hv-line); }
.hv-tabs .tab-nav button[role="tab"] {
    margin-bottom: -1px;
    border: none !important;
    border-bottom: 2px solid transparent !important;
}
.hv-tabs .tab-nav button[role="tab"][aria-selected="true"] { border-bottom-color: var(--hv-clay) !important; }

/* ── Composition ─────────────────────────────────────────────────── */
.hv-split { gap: 36px !important; align-items: flex-start !important; }
.hv-aside {
    padding: 24px !important;
    background: var(--hv-beige);
    border-radius: var(--hv-radius-lg);
}
.hv-sheet {
    padding: clamp(18px, 3vw, 32px) !important;
    background: var(--hv-ivory);
    border: 1px solid var(--hv-line);
    border-radius: var(--hv-radius-lg);
}
.gradio-container .hv-intro h2,
.gradio-container .hv-intro h3 {
    margin: 0 0 8px;
    font-family: var(--hv-serif);
    font-size: 1.75rem;
    font-weight: 400;
    line-height: 1.2;
    color: var(--hv-ink);
}
.gradio-container .hv-intro p {
    max-width: 58ch;
    margin: 0;
    font-size: 0.92rem;
    color: var(--hv-grey);
}
/* Sage-grey text is darkened on beige to keep contrast */
.gradio-container .hv-aside .hv-intro p { color: #55544C; }

/* ── Controls ────────────────────────────────────────────────────── */
.gradio-container button.primary,
.gradio-container button.secondary {
    transition: background-color .15s ease, border-color .15s ease;
}
.gradio-container button:focus-visible,
.gradio-container a:focus-visible {
    outline: 2px solid var(--hv-clay-deep) !important;
    outline-offset: 2px;
}
.gradio-container .hv-action {
    flex: 0 0 auto !important;
    align-self: flex-start;
    width: auto !important;
    min-width: 190px !important;
}
.gradio-container .hv-action-wide { width: 100% !important; }
.gradio-container input[type="range"] { accent-color: var(--hv-clay); }
.gradio-container #search-box textarea,
.gradio-container #search-box input {
    min-height: 52px;
    padding: 13px 16px !important;
    font-size: 1.1rem;
}
.hv-query-row { align-items: flex-end !important; }
.gradio-container textarea { resize: none; }
.gradio-container textarea::placeholder { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* Example queries */
#hv-examples { margin-top: -6px; }
#hv-examples button {
    padding: 5px 13px !important;
    font-size: 0.86rem;
    color: var(--hv-ink);
    background: transparent;
    border: 1px solid var(--hv-line);
    border-radius: 999px;
    transition: background-color .15s ease, border-color .15s ease;
}
#hv-examples button:hover { background: var(--hv-beige); border-color: var(--hv-sage); }

/* Video upload and player */
.gradio-container .hv-video {
    overflow: hidden;
    background: var(--hv-ivory);
    border: 1px solid var(--hv-line) !important;
    border-radius: var(--hv-radius-lg);
}
.gradio-container .hv-upload { border: 1px dashed #B5AE9F !important; }

/* ── Outputs and empty states ────────────────────────────────────── */
.gradio-container .hv-empty {
    padding: 36px 20px;
    text-align: center;
    color: var(--hv-grey);
    border-top: 1px solid var(--hv-line);
    border-bottom: 1px solid var(--hv-line);
}
.gradio-container .hv-empty strong {
    display: block;
    margin-bottom: 4px;
    font-family: var(--hv-serif);
    font-size: 1.4rem;
    font-weight: 400;
    color: var(--hv-ink);
}
#search-results { min-height: 140px; }
#yt-output, #bench-output, #v2t-output { min-height: 110px; }

/* Search result cards. The markup comes from search_videos(), which carries
   inline styles, so these rules use !important to restyle it from outside. */
#search-results div[style*="grid-template-columns"] {
    grid-template-columns: repeat(auto-fill, minmax(min(250px, 100%), 1fr)) !important;
    gap: 28px 20px !important;
    padding: 14px 0 0 !important;
    border-top: 1px solid var(--hv-line);
}
#search-results div[style*="grid-template-columns"] > div {
    background: var(--hv-ivory) !important;
    border: 1px solid var(--hv-line) !important;
    border-radius: var(--hv-radius) !important;
}
#search-results video {
    display: block;
    max-width: 100%;
    background: var(--hv-ink) !important;
}
#search-results div[style*="#a78bfa"] {
    display: flex;
    flex-wrap: wrap;
    gap: 2px 8px;
    font-size: 0.75rem !important;
    font-variant-numeric: tabular-nums;
    color: var(--hv-sage-deep) !important;
}
#search-results div[style*="#9ca3af"] { color: var(--hv-grey) !important; }
#search-results span[style*="#22c55e"] { color: var(--hv-sage-deep) !important; }
#search-results span[style*="#ef4444"] { color: var(--hv-brick) !important; }
#search-results p[style*="#a78bfa"] {
    margin: 8px 0 0;
    padding: 8px 12px;
    color: var(--hv-ink) !important;
    background: var(--hv-beige);
    border-left: 3px solid var(--hv-sage);
}

/* Markdown outputs */
.gradio-container #yt-output h2,
.gradio-container #yt-output h3,
.gradio-container #bench-output h2,
.gradio-container #bench-output h3 {
    margin: 0 0 12px;
    font-family: var(--hv-serif);
    font-weight: 400;
    color: var(--hv-ink);
}
.gradio-container #yt-output h2,
.gradio-container #yt-output h3,
.gradio-container #bench-output h2 { font-size: 1.5rem; }
.gradio-container #bench-output h3 { margin-top: 26px; font-size: 1.25rem; }
#bench-output { overflow-x: auto; }
.gradio-container #bench-output table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.88rem;
    font-variant-numeric: tabular-nums;
}
.gradio-container #bench-output thead,
.gradio-container #bench-output tbody,
.gradio-container #bench-output tr { border: none; }
.gradio-container #bench-output table { border: none; }
.gradio-container #bench-output td:not(:first-child),
.gradio-container #bench-output th { white-space: nowrap; }
.gradio-container #bench-output th,
.gradio-container #bench-output td {
    padding: 9px 12px;
    text-align: left;
    background: transparent;
    border: none;
    border-bottom: 1px solid var(--hv-line);
}
.gradio-container #bench-output th {
    font-weight: 700;
    border-bottom: 1px solid var(--hv-ink);
}
.gradio-container #v2t-output p:first-child:has(strong) {
    font-family: var(--hv-serif);
    font-size: 1.45rem;
    line-height: 1.6;
}
.gradio-container #v2t-output p:first-child > strong {
    display: block;
    font-family: var(--hv-sans);
    font-size: 0.85rem;
    color: var(--hv-sage-deep);
}
.gradio-container code {
    padding: 1px 6px;
    color: var(--hv-ink);
    background: var(--hv-beige);
    border-radius: 4px;
}
.gradio-container .hv-aside code { background: var(--hv-ivory); }

/* ── Footer ──────────────────────────────────────────────────────── */
.hv-footer {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 6px 24px;
    margin: 48px 0 0;
    padding: 18px 0 28px;
    font-size: 0.82rem;
    color: var(--hv-grey);
    border-top: 1px solid var(--hv-line);
}
.gradio-container .hv-footer a { margin: 0; padding: 0; color: var(--hv-clay-deep); font-weight: 600; }

/* ── Responsive and motion ───────────────────────────────────────── */
/* Gradio scopes rules inside @media to its content wrapper, so selectors here
   must not start with .gradio-container or they will never match. */
@media (max-width: 640px) {
    .hv-masthead { padding-top: 14px; }
    .hv-masthead ul { display: grid; grid-template-columns: 1fr 1fr; gap: 4px 12px; }
    .hv-masthead li { margin: 0; padding: 0; border: none; line-height: 1.4; }
    .hv-ridge { height: 26px; }
    .hv-tabs button[role="tab"],
    .hv-tabs [aria-hidden="true"] button {
        padding-left: clamp(2px, 0.8vw, 8px) !important;
        padding-right: clamp(2px, 0.8vw, 8px) !important;
        font-size: 0.8rem !important;
    }
    .hv-tabs [role="tablist"] {
        width: calc(100% + clamp(2px, 0.8vw, 8px));
        margin-left: calc(-1 * clamp(2px, 0.8vw, 8px));
    }
    .hv-query-row { flex-direction: column; align-items: stretch !important; }
    .hv-query-row > * { width: 100%; min-width: 100% !important; }
    #bench-output th, #bench-output td { padding-left: 4px !important; padding-right: 4px !important; }
    #bench-output table { font-size: 0.78rem !important; }
    #search-box textarea { font-size: 1rem; }
    .hv-split { gap: 28px !important; }
    .hv-aside { padding: 18px !important; }
    .hv-action { align-self: stretch; width: 100% !important; }
}
@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; }
}
"""

HERO_HTML = """
<header class="hv-masthead">
  <div class="hv-masthead-row">
    <h1>हिमाल-VRS</h1>
    <p>Describe a moment in Nepali or English and jump straight to the matching video.
       Mark results as relevant or not, and the next search learns from you.</p>
  </div>
  <ul>
    <li>755 Nepali videos</li>
    <li>X-CLIP + M-CLIP search</li>
    <li>Rocchio relevance feedback</li>
    <li>Nepali and English queries</li>
  </ul>
  <svg class="hv-ridge" viewBox="0 0 1200 40" preserveAspectRatio="none" aria-hidden="true">
    <path d="M0 37 H610 L668 24 L700 29 L752 10 L786 21 L822 3 L868 26 L902 18 L946 31 L988 14 L1040 30 L1082 23 L1130 37 H1200"
          fill="none" stroke="#A36F50" stroke-width="1.25" vector-effect="non-scaling-stroke"/>
  </svg>
</header>
"""

with gr.Blocks(
    title="🏔️ हिमाल-VRS | Nepali Video Retrieval",
    theme=THEME,
    css=CUSTOM_CSS,
) as demo:

    # ── Header ──
    gr.HTML(HERO_HTML)

    # Hidden session state &s ZeroGPU supervisor compliance
    session_state = gr.State("")
    _gpu_btn = gr.Button("GPU", visible=False)
    _gpu_out = gr.Textbox(visible=False)
    _gpu_btn.click(fn=zero_gpu_keepalive, inputs=[], outputs=[_gpu_out])

    with gr.Tabs(elem_classes="hv-tabs"):

        # ━━━━━━ TAB 1: VIDEO SEARCH ━━━━━━
        with gr.Tab("Search", id="search"):
            with gr.Row(elem_classes="hv-split"):

                # Main column: query and results
                with gr.Column(scale=7, min_width=440):
                    with gr.Row(elem_classes="hv-query-row"):
                        search_input = gr.Textbox(
                            label="Search Query (Nepali or English)",
                            placeholder="e.g. हिमालको दृश्य, dancing in festival, temple prayer ...",
                            scale=4,
                            elem_id="search-box",
                        )
                        top_k_slider = gr.Slider(
                            minimum=3, maximum=24, value=6, step=3,
                            label="Results",
                            scale=1,
                        )
                    search_btn = gr.Button(
                        "Search videos", variant="primary", size="lg", elem_classes="hv-action",
                    )
                    gr.Examples(
                        examples=[
                            ["हिमालको दृश्य"],
                            ["dancing in festival"],
                            ["temple prayer"],
                            ["मन्दिरमा पूजा"],
                            ["people cooking food"],
                        ],
                        inputs=[search_input],
                        label="Try a query",
                        elem_id="hv-examples",
                    )
                    search_results = gr.HTML(
                        value=(
                            "<div class='hv-empty'><strong>No search yet</strong>"
                            "Type a query or pick an example to see matching videos.</div>"
                        ),
                        label="Results",
                        elem_id="search-results",
                    )

                    search_btn.click(
                        fn=search_videos,
                        inputs=[search_input, top_k_slider, session_state],
                        outputs=[search_results, session_state],
                    )
                    search_input.submit(
                        fn=search_videos,
                        inputs=[search_input, top_k_slider, session_state],
                        outputs=[search_results, session_state],
                    )

                # Side column: relevance feedback
                with gr.Column(scale=3, min_width=270, elem_classes="hv-aside"):
                    gr.Markdown(
                        "### Relevance feedback\n\n"
                        "Tell the system which result was right or wrong. "
                        "Searching the same query again will rank videos using your feedback "
                        "(Rocchio method).",
                        elem_classes="hv-intro",
                    )
                    fb_vid_id = gr.Textbox(label="Video ID", placeholder="e.g. clip_42")
                    fb_relevant = gr.Radio(
                        choices=["👍 Relevant", "👎 Not Relevant"],
                        label="Feedback",
                        value="👍 Relevant",
                    )
                    fb_query = gr.Textbox(label="For Query", placeholder="same query you searched")
                    fb_btn = gr.Button("Send feedback", variant="primary", elem_classes="hv-action-wide")
                    fb_output = gr.Markdown()

            def _handle_feedback(vid_id, rel_choice, query_text, sid):
                is_rel = rel_choice == "👍 Relevant"
                return submit_feedback(vid_id, is_rel, query_text, sid)

            fb_btn.click(
                fn=_handle_feedback,
                inputs=[fb_vid_id, fb_relevant, fb_query, session_state],
                outputs=[fb_output],
            )

        # ━━━━━━ TAB 2: YOUTUBE SEARCH ━━━━━━
        with gr.Tab("YouTube search", id="youtube"):
            with gr.Row(elem_classes="hv-split"):

                # Source column: where the video comes from and what to find
                with gr.Column(scale=2, min_width=320, elem_classes="hv-aside"):
                    gr.Markdown(
                        "### Find a moment\n\n"
                        "Paste a YouTube link, or upload a video file, and describe the moment you want. "
                        "An uploaded video stays loaded, so you can run as many searches on it as you like "
                        "until you remove it with the ✕ button. The best match plays automatically.",
                        elem_classes="hv-intro",
                    )
                    yt_url = gr.Textbox(
                        label="YouTube URL",
                        placeholder="https://www.youtube.com/watch?v=...",
                    )
                    yt_upload = gr.Video(
                        label="Or upload a video file", elem_classes=["hv-video", "hv-upload"],
                    )
                    yt_query = gr.Textbox(
                        label="What are you looking for?",
                        placeholder="e.g. the part where people are dancing",
                    )
                    yt_btn = gr.Button(
                        "Find the moment", variant="primary", size="lg", elem_classes="hv-action-wide",
                    )

                # Result column: ranked moments and the player
                with gr.Column(scale=3, min_width=320):
                    yt_seek = gr.Number(value=-1, visible=False)
                    yt_output = gr.Markdown(
                        value=(
                            "<div class='hv-empty'><strong>No moments yet</strong>"
                            "Add a video and describe what to look for.</div>"
                        ),
                        label="Results",
                        elem_id="yt-output",
                    )
                    yt_player = gr.Video(
                        label="Best match player", interactive=False, elem_id="yt-player",
                        elem_classes="hv-video",
                    )

            _SEEK_JS = """
            (t) => {
                if (t === null || t === undefined || t < 0) return [];
                const seek = (tries) => {
                    const v = document.querySelector('#yt-player video');
                    if (!v) { if (tries > 0) setTimeout(() => seek(tries - 1), 300); return; }
                    const go = () => { v.currentTime = t; v.play().catch(() => {}); };
                    if (v.readyState >= 1) go();
                    v.addEventListener('loadedmetadata', go, { once: true });
                };
                setTimeout(() => seek(30), 400);
                return [];
            }
            """

            yt_btn.click(
                fn=youtube_search,
                inputs=[yt_url, yt_query, yt_upload],
                outputs=[yt_output, yt_player, yt_seek],
            ).then(fn=None, inputs=[yt_seek], outputs=None, js=_SEEK_JS)

            # Removing the uploaded video (✕) forgets it and resets the results
            yt_upload.clear(
                fn=clear_youtube_video,
                inputs=None,
                outputs=[yt_output, yt_player, yt_seek],
            )

        # ━━━━━━ TAB 3: BENCHMARK ━━━━━━
        with gr.Tab("Benchmark", id="benchmark"):
            with gr.Row(elem_classes="hv-split"):
                with gr.Column(scale=1, min_width=270):
                    gr.Markdown(
                        "## Retrieval quality\n\n"
                        "Check retrieval quality against the ground-truth `new.csv` dataset. "
                        "Reports **MRR** (Mean Reciprocal Rank) and **NDCG** across all 755 "
                        "caption→video pairs.",
                        elem_classes="hv-intro",
                    )
                    bench_btn = gr.Button(
                        "Run benchmark", variant="primary", size="lg", elem_classes="hv-action",
                    )
                with gr.Column(scale=2, min_width=320, elem_classes="hv-sheet"):
                    bench_output = gr.Markdown(
                        value=(
                            "<div class='hv-empty'><strong>No report yet</strong>"
                            "Run the benchmark to see the scores here.</div>"
                        ),
                        label="Results",
                        elem_id="bench-output",
                    )

            bench_btn.click(fn=run_benchmark, inputs=[], outputs=[bench_output])

        # ━━━━━━ TAB 4: V2T DESCRIBE ━━━━━━
        with gr.Tab("Describe video", id="v2t"):
            with gr.Row(elem_classes="hv-split"):
                with gr.Column(scale=1, min_width=270):
                    gr.Markdown(
                        "## Video to text\n\n"
                        "Enter a **video ID** (e.g. `clip_42`) to get a Nepali caption, "
                        "picked by zero-shot retrieval from the full caption pool.",
                        elem_classes="hv-intro",
                    )
                    v2t_input = gr.Textbox(label="Video ID", placeholder="clip_42")
                    v2t_btn = gr.Button(
                        "Generate caption", variant="primary", size="lg", elem_classes="hv-action",
                    )
                with gr.Column(scale=2, min_width=320, elem_classes="hv-sheet"):
                    v2t_output = gr.Markdown(
                        value=(
                            "<div class='hv-empty'><strong>No caption yet</strong>"
                            "Enter a video ID to generate one.</div>"
                        ),
                        label="Generated Caption",
                        elem_id="v2t-output",
                    )

            v2t_btn.click(fn=describe_video, inputs=[v2t_input], outputs=[v2t_output])

    # ── Footer ──
    gr.HTML(
        "<div class='hv-footer'>"
        "<span>Built with X-CLIP + M-CLIP, FAISS and Gradio. 755 Nepali videos, "
        "Rocchio relevance feedback.</span>"
        "<span>Made by <a href='https://github.com/darwinacharya' target='_blank' "
        "rel='noopener'>@darwinacharya</a></span>"
        "</div>"
    )


# ── Launch ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch()