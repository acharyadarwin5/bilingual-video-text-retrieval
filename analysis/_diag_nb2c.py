# -*- coding: utf-8 -*-
"""Check NB2 cell 9 (aggregation eval) for OOM."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

nb2_path = "D:/t2v_v2t/analysis/02_aggregation_finetuning_eval.ipynb"
with open(nb2_path, "r", encoding="utf-8") as f:
    nb2 = json.load(f)

c = nb2["cells"][9]
src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
print("=== CELL 9 ===")
print(src)
