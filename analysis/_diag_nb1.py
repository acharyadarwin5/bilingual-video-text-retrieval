# -*- coding: utf-8 -*-
"""Diagnose NB1: find where functions are defined and where they're missing."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

nb1 = json.load(open("D:/t2v_v2t/analysis/01_eda_embeddings_baselines.ipynb", encoding="utf-8"))

# Show all code cells with their index and first line
print("=== ALL CODE CELLS ===")
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        first_line = src.split("\n")[0].strip()[:100]
        print(f"  Cell {i}: {first_line}")

# Check what's used but not defined
print("\n=== FUNCTIONS CALLED BUT NOT DEFINED ===")
all_defs = set()
all_calls = set()
for i, c in enumerate(nb1["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    import re
    for m in re.finditer(r"def\s+(\w+)", src):
        all_defs.add(m.group(1))
    for m in re.finditer(r"(\w+)\s*\(", src):
        all_calls.add(m.group(1))

print(f"  Defined: {sorted(all_defs)}")
missing = all_calls - all_defs - {"os", "sys", "json", "torch", "np", "pd", "print", "len", "sorted", "set", "open", "range", "enumerate", "str", "int", "float", "max", "min", "isinstance", "all", "any", "abs", "round", "type", "list", "dict", "tuple", "sum", "re", "cv2", "plt", "ax", "F", "nn", "tqdm", "time", "json", "glob", "random", "warnings", "time_report", "elapsed", "remaining_hours", "ensure_pkg", "analyze_tokens", "encode_texts", "eval_single", "dcg_at_k", "ndcg_at_k", "mrr", "hits_at_k", "map_at_r", "get_trainable_params", "count_params", "apply_lora"}
print(f"  Possibly missing: {sorted(missing)}")
