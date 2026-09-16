# -*- coding: utf-8 -*-
"""Diagnose NB2 OOM and add memory management."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

nb2_path = "D:/t2v_v2t/analysis/02_aggregation_finetuning_eval.ipynb"
with open(nb2_path, "r", encoding="utf-8") as f:
    nb2 = json.load(f)

print(f"Total cells: {len(nb2['cells'])}")
print("\n=== ALL CODE CELLS ===")
for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] == "code":
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        first_line = src.split("\n")[0].strip()[:120]
        print(f"  Cell {i}: {first_line}")

# Check for memory-heavy patterns
print("\n=== MEMORY-HEAVY PATTERNS ===")
for i, c in enumerate(nb2["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
    if "torch.load" in src or ".to(DEVICE)" in src or "AutoModel.from_pretrained" in src:
        has_gc = "torch.cuda.empty_cache()" in src or "gc.collect()" in src
        print(f"  Cell {i}: loads/moves to GPU | gc: {has_gc} | {src[:80].replace(chr(10), ' | ')}")
