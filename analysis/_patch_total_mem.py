# -*- coding: utf-8 -*-
"""Fix total_mem -> total_memory in both notebooks."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

for name in ["01_eda_embeddings_baselines.ipynb", "02_aggregation_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    
    fixed = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src_lines = c["source"] if isinstance(c["source"], list) else [c["source"]]
        new_lines = []
        for line in src_lines:
            if "total_mem" in line:
                line = line.replace("total_mem", "total_memory")
                fixed += 1
            new_lines.append(line)
        if fixed > 0:
            nb["cells"][i]["source"] = new_lines
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    
    print(f"{name}: fixed {fixed} total_mem -> total_memory")

# Validate
print("\n=== VALIDATING ===")
for name in ["01_eda_embeddings_baselines.ipynb", "02_aggregation_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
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
