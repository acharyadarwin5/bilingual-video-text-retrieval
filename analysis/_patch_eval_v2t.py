# -*- coding: utf-8 -*-
"""
Major patch: Add V2T evaluation + single-frame image baseline + fix eval_single in NB2.

Evaluation framework:
  - T2V: text query -> retrieve video from gallery
  - V2T: video query -> retrieve text from gallery
  - Single-frame baseline: 1 frame per video (image-text, natural SigLIP2 baseline)
  - Multi-frame (current): 8 frames per video (video-text, our extension)
"""
import json, sys, os, re
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"


def load_nb(name):
    p = os.path.join(DIR, name)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f), p

def save_nb(nb, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)


# ╔══════════════════════════════════════════════════════════════╗
# ║  METRICS CELL (shared) — insert into both notebooks          ║
# ╚══════════════════════════════════════════════════════════════╝

METRICS_CELL = [
    '# ── comprehensive metrics (T2V + V2T) ──\n',
    'import torch.nn.functional as F\n',
    '\n',
    'def dcg_at_k(relevance, k):\n',
    '    rel = np.asarray(relevance)[:k]\n',
    '    return np.sum(rel / np.log2(np.arange(2, len(rel) + 2)))\n',
    '\n',
    'def ndcg_at_k(scores, relevant_idx, k):\n',
    '    n = len(scores)\n',
    '    rel = np.zeros(n)\n',
    '    for idx in relevant_idx:\n',
    '        if idx < n: rel[idx] = 1.0\n',
    '    ideal = np.sort(rel)[::-1][:k]\n',
    '    ideal_dcg = dcg_at_k(ideal, k)\n',
    '    if ideal_dcg == 0: return 0.0\n',
    '    order = np.argsort(-scores)[:k]\n',
    '    actual_dcg = dcg_at_k(rel[order], k)\n',
    '    return actual_dcg / ideal_dcg\n',
    '\n',
    'def mrr_at_k(scores, relevant_idx, k):\n',
    '    order = np.argsort(-scores)[:k]\n',
    '    for rank, idx in enumerate(order, 1):\n',
    '        if idx in relevant_idx:\n',
    '            return 1.0 / rank\n',
    '    return 0.0\n',
    '\n',
    'def map_at_k(scores, relevant_idx, k):\n',
    '    order = np.argsort(-scores)[:k]\n',
    '    hits = 0; sum_precision = 0.0\n',
    '    n_rel = len(relevant_idx)\n',
    '    if n_rel == 0: return 0.0\n',
    '    for rank, idx in enumerate(order, 1):\n',
    '        if idx in relevant_idx:\n',
    '            hits += 1\n',
    '            sum_precision += hits / rank\n',
    '    return sum_precision / n_rel\n',
    '\n',
    'def hits_at_k(scores, relevant_idx, k):\n',
    '    order = np.argsort(-scores)[:k]\n',
    '    return 1.0 if any(idx in relevant_idx for idx in order) else 0.0\n',
    '\n',
    'def _eval_retrieval(query_embs, gallery_embs, q2g_map, k_list=(1, 5, 10)):\n',
    '    """Core retrieval evaluation. Returns dict of metrics."""\n',
    '    Q = F.normalize(query_embs, dim=1).numpy()\n',
    '    G = F.normalize(gallery_embs, dim=1).numpy()\n',
    '    S = Q @ G.T\n',
    '    n_q = S.shape[0]\n',
    '    results = {f"R@{k}": [] for k in k_list}\n',
    '    results["mAP"] = []; results["nDCG@10"] = []; results["MRR"] = []\n',
    '    results["DCG@10"] = []; results["MAP@10"] = []; results["HITS@1"] = []\n',
    '    # reverse map: query -> set of relevant gallery indices\n',
    '    q2g = {}\n',
    '    for g_idx, q_indices in q2g_map.items():\n',
    '        for q_idx in q_indices:\n',
    '            q2g.setdefault(q_idx, set()).add(g_idx)\n',
    '    for q_idx in range(n_q):\n',
    '        scores = S[q_idx]\n',
    '        rel_set = q2g.get(q_idx, set())\n',
    '        if not rel_set: continue\n',
    '        rel_arr = sorted(rel_set)\n',
    '        for k in k_list:\n',
    '            top_k = np.argsort(-scores)[:k]\n',
    '            results[f"R@{k}"].append(1.0 if any(r in rel_arr for r in top_k) else 0.0)\n',
    '        order = np.argsort(-scores)\n',
    '        hits = 0; ap = 0.0\n',
    '        for rank, g_idx in enumerate(order, 1):\n',
    '            if g_idx in rel_set:\n',
    '                hits += 1; ap += hits / rank\n',
    '        results["mAP"].append(ap / len(rel_arr) if rel_arr else 0.0)\n',
    '        results["nDCG@10"].append(ndcg_at_k(scores, rel_arr, 10))\n',
    '        results["MRR"].append(mrr_at_k(scores, rel_arr, 10))\n',
    '        rel_binary = np.zeros(len(scores))\n',
    '        for ri in rel_arr:\n',
    '            if ri < len(rel_binary): rel_binary[ri] = 1.0\n',
    '        results["DCG@10"].append(dcg_at_k(rel_binary[np.argsort(-scores)], 10))\n',
    '        results["MAP@10"].append(map_at_k(scores, rel_arr, 10))\n',
    '        results["HITS@1"].append(hits_at_k(scores, rel_arr, 1))\n',
    '    return {k: float(np.mean(v)) for k, v in results.items() if v}\n',
    '\n',
    'def eval_t2v(text_embs, gallery_embs, gallery_to_query, k_list=(1, 5, 10)):\n',
    '    """Text-to-Video retrieval: each text queries the video gallery."""\n',
    '    return _eval_retrieval(text_embs, gallery_embs, gallery_to_query, k_list)\n',
    '\n',
    'def eval_v2t(text_embs, gallery_embs, gallery_to_query, k_list=(1, 5, 10)):\n',
    '    """Video-to-Text retrieval: each video queries the text gallery.\n',
    '    Inverts the similarity matrix direction."""\n',
    '    # Build reverse map: for each text (gallery), which videos (queries) are relevant\n',
    '    v2t_map = {}  # text_idx -> list of video indices\n',
    '    for v_idx, t_indices in gallery_to_query.items():\n',
    '        for t_idx in t_indices:\n',
    '            v2t_map.setdefault(t_idx, []).append(v_idx)\n',
    '    return _eval_retrieval(gallery_embs, text_embs, v2t_map, k_list)\n',
    '\n',
    'def comprehensive_eval(query_embs, gallery_embs, gallery_to_query_map, k_list=(1, 5, 10)):\n',
    '    """Legacy wrapper — calls eval_t2v for backward compatibility."""\n',
    '    return eval_t2v(query_embs, gallery_embs, gallery_to_query_map, k_list)\n',
    '\n',
    'def eval_single(text_embs, gallery_embs, gallery_to_query, k_list=(1, 5, 10)):\n',
    '    """Alias for eval_t2v — used by NB2 aggregation/finetuning cells."""\n',
    '    return eval_t2v(text_embs, gallery_embs, gallery_to_query, k_list)\n',
    '\n',
    'print("Metrics loaded: R@1/5/10, mAP, nDCG@10, DCG@10, MRR, MAP@10, HITS@1")\n',
    'print("Directions: T2V (text->video) + V2T (video->text)")',
]


# ╔══════════════════════════════════════════════════════════════╗
# ║  PATCH NB1                                                   ║
# ╚══════════════════════════════════════════════════════════════╝
print("=== PATCHING NB1 ===")
nb1, path1 = load_nb("01_eda_embeddings_baselines.ipynb")

# ── Replace metrics cell (cell 31) with new version ──
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "def dcg_at_k" in src:
            nb1["cells"][i]["source"] = METRICS_CELL
            print(f"  Replaced metrics cell at {i}")
            break

# ── Replace gallery build cell (cell 32) with single-frame + multi-frame ──
GALLERY_BUILD_CELL = [
    '# ── build galleries: single-frame (image) + multi-frame (video) ──\n',
    'frame_ids = json.load(open(FRAME_IDS_FILE))\n',
    'vid_lookup = {v: i for i, v in enumerate(frame_ids)}\n',
    '\n',
    'master_valid = master[master["video_filename"].isin(vid_lookup)].reset_index(drop=True)\n',
    'vid_indices = np.array([vid_lookup[v] for v in master_valid["video_filename"]])\n',
    '\n',
    'unique_vids = np.unique(vid_indices)\n',
    '\n',
    '# Multi-frame gallery: mean pool over all 8 frames per video\n',
    'gallery_multi = frame_embs[unique_vids].mean(dim=1)  # (N_vids, D)\n',
    'gallery_multi = F.normalize(gallery_multi, dim=1)\n',
    '\n',
    '# Single-frame gallery: use first frame only (image-text baseline)\n',
    'gallery_single = frame_embs[unique_vids, 0, :]  # (N_vids, D) — frame 0 only\n',
    'gallery_single = F.normalize(gallery_single, dim=1)\n',
    '\n',
    '# Relevance map: for each video (gallery index), which query rows reference it\n',
    'gallery_to_query = {}\n',
    'for q_idx, v_idx in enumerate(vid_indices):\n',
    '    g_pos = int(np.searchsorted(unique_vids, v_idx))\n',
    '    gallery_to_query.setdefault(g_pos, []).append(q_idx)\n',
    '\n',
    'print(f"Gallery: {len(unique_vids)} unique videos")\n',
    'print(f"  Single-frame gallery: {gallery_single.shape} (image-text baseline)")\n',
    'print(f"  Multi-frame gallery:  {gallery_multi.shape} (video-text, 8 frames)")\n',
    'print(f"  Queries: EN={text_en_embs.shape[0]}, NE={text_ne_embs.shape[0]}")',
]

for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "gallery_mean = frame_embs" in src and "gallery_to_query" in src:
            nb1["cells"][i]["source"] = GALLERY_BUILD_CELL
            print(f"  Replaced gallery build cell at {i}")
            break

# ── Replace evaluation cell (cell 33) with T2V + V2T + image + video ──
EVAL_CELL = [
    '# ── evaluate all settings: T2V + V2T, single-frame + multi-frame ──\n',
    'all_results = []\n',
    '\n',
    'gallery_configs = [\n',
    '    ("Single-frame", gallery_single),  # image-text baseline\n',
    '    ("Multi-frame",  gallery_multi),   # video-text (our extension)\n',
    ']\n',
    '\n',
    'for gallery_name, gallery in gallery_configs:\n',
    '    for lang, text_embs, lang_name in [("en", text_en_embs, "EN"), ("ne", text_ne_embs, "NE")]:\n',
    '        # T2V: text -> video\n',
    '        r = eval_t2v(text_embs, gallery, gallery_to_query)\n',
    '        r["language"] = lang_name\n',
    '        r["method"] = f"Mean Pool (frozen) + {gallery_name}"\n',
    '        r["task"] = "T2V"\n',
    '        r["gallery"] = gallery_name\n',
    '        all_results.append(r)\n',
    '        t2v_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items())\n',
    '                            if k not in ("language", "method", "task", "gallery"))\n',
    '        print(f"[{lang_name}][{gallery_name}][T2V] {t2v_str}")\n',
    '\n',
    '        # V2T: video -> text\n',
    '        r = eval_v2t(text_embs, gallery, gallery_to_query)\n',
    '        r["language"] = lang_name\n',
    '        r["method"] = f"Mean Pool (frozen) + {gallery_name}"\n',
    '        r["task"] = "V2T"\n',
    '        r["gallery"] = gallery_name\n',
    '        all_results.append(r)\n',
    '        v2t_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items())\n',
    '                            if k not in ("language", "method", "task", "gallery"))\n',
    '        print(f"[{lang_name}][{gallery_name}][V2T] {v2t_str}")\n',
    '\n',
    '# Bilingual (concat EN+NE)\n',
    'bilingual_embs = F.normalize(torch.cat([text_en_embs, text_ne_embs], dim=1), dim=1)\n',
    'bilingual_gallery_multi = F.normalize(torch.cat([gallery_multi, gallery_multi], dim=1), dim=1)\n',
    'bilingual_gallery_single = F.normalize(torch.cat([gallery_single, gallery_single], dim=1), dim=1)\n',
    'bilingual_q2g = {}\n',
    'for q_idx in range(len(master_valid)):\n',
    '    g_pos = int(np.searchsorted(unique_vids, vid_indices[q_idx]))\n',
    '    bilingual_q2g.setdefault(g_pos, []).append(q_idx)\n',
    '    bilingual_q2g.setdefault(g_pos, []).append(q_idx + len(master_valid))\n',
    '\n',
    'for gallery_name, bi_gallery in [("Single-frame", bilingual_gallery_single),\n',
    '                                  ("Multi-frame",  bilingual_gallery_multi)]:\n',
    '    for task_name, eval_fn in [("T2V", eval_t2v), ("V2T", eval_v2t)]:\n',
    '        r = eval_fn(bilingual_embs, bi_gallery, bilingual_q2g)\n',
    '        r["language"] = "EN+NE"\n',
    '        r["method"] = f"Mean Pool (frozen) + {gallery_name}"\n',
    '        r["task"] = task_name\n',
    '        r["gallery"] = gallery_name\n',
    '        all_results.append(r)\n',
    '        res_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items())\n',
    '                            if k not in ("language", "method", "task", "gallery"))\n',
    '        print(f"[EN+NE][{gallery_name}][{task_name}] {res_str}")\n',
    '\n',
    'print(f"\\nTotal evaluations: {len(all_results)} (3 langs x 2 galleries x 2 tasks + bilingual)")',
]

for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "for lang, text_embs, lang_name" in src and "comprehensive_eval" in src:
            nb1["cells"][i]["source"] = EVAL_CELL
            print(f"  Replaced evaluation cell at {i}")
            break

# ── Replace save results cell to include gallery and task columns ──
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "results_df = pd.DataFrame" in src and "baseline_results.csv" in src:
            nb1["cells"][i]["source"] = [
                '# ── save results ──\n',
                'results_df = pd.DataFrame(all_results)\n',
                'results_df.to_csv(os.path.join(OUTPUT_DIR, "baseline_results.csv"), index=False)\n',
                'print("\\n" + "=" * 80)\n',
                'print("BASELINE RESULTS (paper-ready table)")\n',
                'print("=" * 80)\n',
                'display_cols = ["method", "language", "task", "gallery", "R@1", "R@5", "R@10", "mAP", "nDCG@10", "MRR"]\n',
                'available = [c for c in display_cols if c in results_df.columns]\n',
                'print(results_df[available].to_string(index=False))\n',
                '\n',
                '# Summary comparison table\n',
                'print("\\n" + "=" * 80)\n',
                'print("IMAGE vs VIDEO GALLERY COMPARISON")\n',
                'print("=" * 80)\n',
                'for task in ["T2V", "V2T"]:\n',
                '    subset = results_df[results_df["task"] == task]\n',
                '    single = subset[subset["gallery"] == "Single-frame"]["R@1"].mean()\n',
                '    multi = subset[subset["gallery"] == "Multi-frame"]["R@1"].mean()\n',
                '    print(f"  {task}: Single-frame R@1={single:.4f} | Multi-frame R@1={multi:.4f} | Delta={multi-single:+.4f}")\n',
                '\n',
                'time_report("baseline evaluation")',
            ]
            print(f"  Replaced save results cell at {i}")
            break

save_nb(nb1, path1)
print(f"NB1 saved: {path1}")


# ╔══════════════════════════════════════════════════════════════╗
# ║  PATCH NB2                                                   ║
# ╚══════════════════════════════════════════════════════════════╝
print("\n=== PATCHING NB2 ===")
nb2, path2 = load_nb("02_aggregation_finetuning_eval.ipynb")

# ── Find if metrics cell exists, if not insert after cell 6 (build index) ──
has_metrics = False
for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "def eval_single" in src or "def _eval_retrieval" in src:
            # Replace with new metrics
            nb2["cells"][i]["source"] = METRICS_CELL
            has_metrics = True
            print(f"  Replaced metrics at cell {i}")
            break

if not has_metrics:
    # Insert metrics cell after cell 6 (build index)
    metrics_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": METRICS_CELL,
    }
    nb2["cells"].insert(7, metrics_cell)
    print("  Inserted metrics cell at index 7")

# ── Fix aggregation eval cell (cell 9) to also do V2T ──
for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "AGG_METHODS" in src and "all_rows = []" in src and "vid_gallery = agg_module" in src:
            nb2["cells"][i]["source"] = [
                '# -- evaluate all methods (T2V + V2T, incremental saves) --\n',
                'AGG_CSV = os.path.join(OUTPUT_DIR, "aggregation_comparison.csv")\n',
                'all_rows = []\n',
                'completed_methods = set()\n',
                '\n',
                'if os.path.exists(AGG_CSV):\n',
                '    existing = pd.read_csv(AGG_CSV)\n',
                '    all_rows = existing.to_dict("records")\n',
                '    completed_methods = set(existing["method"].unique())\n',
                '    print(f"Resuming: {len(completed_methods)} methods already completed")\n',
                '\n',
                'for name, agg_module in AGG_METHODS.items():\n',
                '    if name in completed_methods:\n',
                '        print(f"  Skipping {name} (already done)")\n',
                '        continue\n',
                '    agg_module.eval()\n',
                '    with torch.no_grad():\n',
                '        vid_gallery = agg_module(frame_embs[unique_vids])\n',
                '        vid_gallery = F.normalize(vid_gallery, dim=1)\n',
                '\n',
                '        for lang, text_embs, lang_name in [("en", text_en, "EN"), ("ne", text_ne, "NE")]:\n',
                '            # T2V\n',
                '            r = eval_t2v(text_embs, vid_gallery, gallery_to_query)\n',
                '            r["method"] = name; r["language"] = lang_name; r["task"] = "T2V"\n',
                '            all_rows.append(r)\n',
                '            r_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items())\n',
                '                               if k not in ("method", "language", "task"))\n',
                '            print(f"{name:20s} | {lang_name} | T2V | {r_str}")\n',
                '            # V2T\n',
                '            r = eval_v2t(text_embs, vid_gallery, gallery_to_query)\n',
                '            r["method"] = name; r["language"] = lang_name; r["task"] = "V2T"\n',
                '            all_rows.append(r)\n',
                '            r_str = " | ".join(f"{k}={v:.4f}" for k, v in sorted(r.items())\n',
                '                               if k not in ("method", "language", "task"))\n',
                '            print(f"{name:20s} | {lang_name} | V2T | {r_str}")\n',
                '\n',
                '    pd.DataFrame(all_rows).to_csv(AGG_CSV, index=False)\n',
                '    time_report(name)',
            ]
            print(f"  Fixed aggregation eval cell at {i} (T2V + V2T)")
            break

# ── Fix final results cell to include task column ──
for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if 'display_cols = ["method", "language", "stage"' in src:
            nb2["cells"][i]["source"] = [
                '# ── combine all results ──\n',
                'frozen_df = pd.read_csv(os.path.join(OUTPUT_DIR, "aggregation_comparison.csv"))\n',
                'frozen_df["stage"] = "frozen"\n',
                '\n',
                'for r in ft_results:\n',
                '    row = {"method": r["config"], "language": r["config"].split("-")[0].upper(),\n',
                '           "R@1": r["best_r1"], "stage": "finetuned", "task": "T2V"}\n',
                '    frozen_df = pd.concat([frozen_df, pd.DataFrame([row])], ignore_index=True)\n',
                '\n',
                'print("=" * 80)\n',
                'print("COMPREHENSIVE RESULTS (paper-ready)")\n',
                'print("=" * 80)\n',
                'display_cols = ["method", "language", "stage", "task", "R@1", "R@5", "R@10", "mAP", "nDCG@10", "MRR", "MAP@10", "HITS@1"]\n',
                'available = [c for c in display_cols if c in frozen_df.columns]\n',
                'print(frozen_df[available].to_string(index=False))\n',
                '\n',
                'frozen_df.to_csv(os.path.join(OUTPUT_DIR, "final_results.csv"), index=False)',
            ]
            print(f"  Fixed final results cell at {i}")
            break

save_nb(nb2, path2)
print(f"NB2 saved: {path2}")


# ╔══════════════════════════════════════════════════════════════╗
# ║  VALIDATE BOTH                                               ║
# ╚══════════════════════════════════════════════════════════════╝
print("\n=== VALIDATING ===")
for name, path in [("NB1", path1), ("NB2", path2)]:
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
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
    if errors == 0:
        print(f"  {name}: all code cells PASS syntax check")
    else:
        print(f"  {name}: {errors} SYNTAX ERRORS")

# Verify eval functions exist in both
print("\n=== VERIFY EVAL FUNCTIONS ===")
for name, path in [("NB1", path1), ("NB2", path2)]:
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    all_defs = set()
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for m in re.finditer(r"def\s+(\w+)", src):
            all_defs.add(m.group(1))
    for fn in ["eval_t2v", "eval_v2t", "eval_single", "_eval_retrieval", "comprehensive_eval"]:
        status = "FOUND" if fn in all_defs else "MISSING"
        print(f"  {name} {fn}: {status}")
