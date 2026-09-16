# -*- coding: utf-8 -*-
"""Check train_and_eval for memory leaks and add cleanup."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

nb2_path = "D:/t2v_v2t/analysis/02_aggregation_finetuning_eval.ipynb"
with open(nb2_path, "r", encoding="utf-8") as f:
    nb2 = json.load(f)

# Check train_and_eval cell (16)
c = nb2["cells"][16]
src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
print("=== CELL 16: train_and_eval ===")
print(src)
print()

# Check cross-lingual cell (20)
c = nb2["cells"][20]
src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
print("=== CELL 20: cross-lingual ===")
print(src[:2000])
