# -*- coding: utf-8 -*-
"""Fix NB1 gallery build: per-caption frame extraction for image-text baseline.
Captions are sequential (describe video as it progresses), so each caption
should map to its corresponding frame, not always frame 0."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

nb1_path = "D:/t2v_v2t/analysis/01_eda_embeddings_baselines.ipynb"
with open(nb1_path, "r", encoding="utf-8") as f:
    nb1 = json.load(f)

# ── Replace gallery build cell with per-caption frame mapping ──
NEW_GALLERY_CELL = [
    '# \u2500\u2500 build galleries: per-caption frame (image) + multi-frame (video) \u2500\u2500\n',
    'frame_ids = json.load(open(FRAME_IDS_FILE))\n',
    'vid_lookup = {v: i for i, v in enumerate(frame_ids)}\n',
    '\n',
    'master_valid = master[master["video_filename"].isin(vid_lookup)].reset_index(drop=True)\n',
    'vid_indices = np.array([vid_lookup[v] for v in master_valid["video_filename"]])\n',
    '\n',
    'unique_vids = np.unique(vid_indices)\n',
    'N_FRAMES = frame_embs.shape[1]  # typically 8\n',
    '\n',
    '# Multi-frame gallery: mean pool over all frames per video\n',
    'gallery_multi = frame_embs[unique_vids].mean(dim=1)  # (N_vids, D)\n',
    'gallery_multi = F.normalize(gallery_multi, dim=1)\n',
    '\n',
    '# Per-caption frame gallery: each caption maps to its sequential frame\n',
    '# Captions are ordered (ord=0..N-1) and describe the video as it progresses.\n',
    '# We match each caption to the frame at its corresponding position.\n',
    'gallery_per_caption = []  # one entry per caption row in master_valid\n',
    'caption_frame_q2g = {}    # caption_idx -> [gallery_idx] (1:1 mapping)\n',
    '\n',
    'for q_idx in range(len(master_valid)):\n',
    '    vid_name = master_valid.iloc[q_idx]["video_filename"]\n',
    '    ord_val  = int(master_valid.iloc[q_idx]["ord"])\n',
    '    vid_idx  = vid_lookup[vid_name]\n',
    '\n',
    '    # count total captions for this video\n',
    '    n_caps = len(master_valid[master_valid["video_filename"] == vid_name])\n',
    '    n_caps = max(n_caps, 1)\n',
    '\n',
    '    # map ordinal to frame index\n',
    '    if n_caps > 1:\n',
    '        frame_idx = ord_val * (N_FRAMES - 1) // (n_caps - 1)\n',
    '    else:\n',
    '        frame_idx = N_FRAMES // 2  # middle frame for single-caption videos\n',
    '    frame_idx = min(frame_idx, N_FRAMES - 1)\n',
    '\n',
    '    # embedding: the specific frame for this caption\n',
    '    frame_emb = frame_embs[vid_idx, frame_idx, :]  # (D,)\n',
    '    gallery_per_caption.append(frame_emb)\n',
    '\n',
    '    # gallery index = position in the list (1:1 with captions)\n',
    '    caption_frame_q2g[q_idx] = [q_idx]\n',
    '\n',
    'gallery_per_caption = torch.stack(gallery_per_caption)  # (N_captions, D)\n',
    'gallery_per_caption = F.normalize(gallery_per_caption, dim=1)\n',
    '\n',
    '# Also build video-level relevance map (for multi-frame gallery)\n',
    'gallery_to_query = {}\n',
    'for q_idx, v_idx in enumerate(vid_indices):\n',
    '    g_pos = int(np.searchsorted(unique_vids, v_idx))\n',
    '    gallery_to_query.setdefault(g_pos, []).append(q_idx)\n',
    '\n',
    'print(f"Galleries built:")\n',
    'print(f"  Per-caption frame gallery: {gallery_per_caption.shape} (image-text, sequential)")\n',
    'print(f"  Multi-frame video gallery: {gallery_multi.shape} (video-text, mean-pooled)")\n',
    'print(f"  Queries: EN={text_en_embs.shape[0]}, NE={text_ne_embs.shape[0]}")\n',
    'print(f"  Caption->frame mapping: {len(caption_frame_q2g)} 1:1 pairs")\n',
    '\n',
    '# Show frame distribution\n',
    'ord_counts = master_valid["ord"].value_counts().sort_index()\n',
    'print(f"  Ordinal distribution: {dict(ord_counts)}")',
]

# Find and replace the gallery build cell
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "gallery_single = frame_embs" in src and "gallery_to_query" in src:
            nb1["cells"][i]["source"] = NEW_GALLERY_CELL
            print(f"  Replaced gallery build cell at index {i}")
            break

# ── Replace evaluation cell to use per-caption frame gallery ──
NEW_EVAL_CELL = [
    '# \u2500\u2500 evaluate all settings: T2V + V2T, per-caption frame + multi-frame \u2500\u2500\n',
    'all_results = []\n',
    '\n',
    'gallery_configs = [\n',
    '    ("Per-caption frame", gallery_per_caption, caption_frame_q2g),  # image-text baseline\n',
    '    ("Multi-frame",       gallery_multi,      gallery_to_query),   # video-text (our extension)\n',
    ']\n',
    '\n',
    'for gallery_name, gallery, q2g in gallery_configs:\n',
    '    for lang, text_embs, lang_name in [("en", text_en_embs, "EN"), ("ne", text_ne_embs, "NE")]:\n',
    '        # T2V: text -> gallery\n',
    '        r = eval_t2v(text_embs, gallery, q2g)\n',
    '        r["language"] = lang_name\n',
    '        r["method"] = f"Mean Pool (frozen) + {gallery_name}"\n',
    '        r["task"] = "T2V"\n',
    '        r["gallery"] = gallery_name\n',
    '        all_results.append(r)\n',
    '        t2v_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items())\n',
    '                            if k not in ("language", "method", "task", "gallery"))\n',
    '        print(f"[{lang_name}][{gallery_name}][T2V] {t2v_str}")\n',
    '\n',
    '        # V2T: gallery -> text\n',
    '        r = eval_v2t(text_embs, gallery, q2g)\n',
    '        r["language"] = lang_name\n',
    '        r["method"] = f"Mean Pool (frozen) + {gallery_name}"\n',
    '        r["task"] = "V2T"\n',
    '        r["gallery"] = gallery_name\n',
    '        all_results.append(r)\n',
    '        v2t_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items())\n',
    '                            if k not in ("language", "method", "task", "gallery"))\n',
    '        print(f"[{lang_name}][{gallery_name}][V2T] {v2t_str}")\n',
    '\n',
    '# Bilingual: concatenate EN+NE embeddings\n',
    'bilingual_embs = F.normalize(torch.cat([text_en_embs, text_ne_embs], dim=1), dim=1)\n',
    '\n',
    '# Bilingual per-caption frame gallery: duplicate entries for EN+NE\n',
    'bi_gallery_pc = F.normalize(torch.cat([gallery_per_caption, gallery_per_caption], dim=1), dim=1)\n',
    'bi_q2g_pc = {}\n',
    'for q_idx in range(len(master_valid)):\n',
    '    bi_q2g_pc.setdefault(q_idx, []).append(q_idx)\n',
    '    bi_q2g_pc.setdefault(q_idx, []).append(q_idx + len(master_valid))\n',
    '\n',
    '# Bilingual multi-frame gallery\n',
    'bi_gallery_mf = F.normalize(torch.cat([gallery_multi, gallery_multi], dim=1), dim=1)\n',
    'bi_q2g_mf = {}\n',
    'for q_idx in range(len(master_valid)):\n',
    '    g_pos = int(np.searchsorted(unique_vids, vid_indices[q_idx]))\n',
    '    bi_q2g_mf.setdefault(g_pos, []).append(q_idx)\n',
    '    bi_q2g_mf.setdefault(g_pos, []).append(q_idx + len(master_valid))\n',
    '\n',
    'for gallery_name, bi_gallery, bi_q2g in [("Per-caption frame", bi_gallery_pc, bi_q2g_pc),\n',
    '                                          ("Multi-frame", bi_gallery_mf, bi_q2g_mf)]:\n',
    '    for task_name, eval_fn in [("T2V", eval_t2v), ("V2T", eval_v2t)]:\n',
    '        r = eval_fn(bilingual_embs, bi_gallery, bi_q2g)\n',
    '        r["language"] = "EN+NE"\n',
    '        r["method"] = f"Mean Pool (frozen) + {gallery_name}"\n',
    '        r["task"] = task_name\n',
    '        r["gallery"] = gallery_name\n',
    '        all_results.append(r)\n',
    '        res_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items())\n',
    '                            if k not in ("language", "method", "task", "gallery"))\n',
    '        print(f"[EN+NE][{gallery_name}][{task_name}] {res_str}")\n',
    '\n',
    'print(f"\\nTotal evaluations: {len(all_results)}")',
]

# Find and replace the evaluation cell
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "for gallery_name, gallery in gallery_configs" in src and "eval_t2v" in src:
            nb1["cells"][i]["source"] = NEW_EVAL_CELL
            print(f"  Replaced evaluation cell at index {i}")
            break

with open(nb1_path, "w", encoding="utf-8") as f:
    json.dump(nb1, f, indent=1, ensure_ascii=False)

# Validate
print("\n=== VALIDATING ===")
errors = 0
for idx, c in enumerate(nb1["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    lines = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
    stripped = "\n".join(lines)
    try:
        compile(stripped, f"NB1_cell{idx}", "exec")
    except SyntaxError as e:
        errors += 1
        print(f"  SYNTAX ERROR cell {idx}: {e}")
if errors == 0:
    print("  NB1: all code cells PASS syntax check")
else:
    print(f"  NB1: {errors} SYNTAX ERRORS")
