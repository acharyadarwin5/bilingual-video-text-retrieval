# -*- coding: utf-8 -*-
"""Add !pip install bitsandbytes before the import in cell 18."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    src18 = "".join(nb["cells"][18]["source"]) if isinstance(nb["cells"][18]["source"], list) else nb["cells"][18]["source"]

    old = "    import bitsandbytes as bnb"
    new = "    !pip install -q bitsandbytes\n    import bitsandbytes as bnb"

    new_src = src18.replace(old, new)
    if new_src != src18:
        lines = new_src.split("\n")
        lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        nb["cells"][18]["source"] = lines
        print(f"  Fixed: {name}")
    else:
        print(f"  WARNING: pattern not found in {name}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

# Validate
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        lines_code = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
        try:
            compile("\n".join(lines_code), f"{name}_c{idx}", "exec")
        except SyntaxError as e:
            print(f"  ERROR {name} cell {idx}: {e}")
    print(f"  {name}: OK")
