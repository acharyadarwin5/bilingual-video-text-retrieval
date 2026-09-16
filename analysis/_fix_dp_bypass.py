# -*- coding: utf-8 -*-
"""Fix: Remove DataParallel bypass (accessing .module directly defeats DataParallel)."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

OLD = ('vision_enc = model.vision_model.module if hasattr(model.vision_model, "module") else model.vision_model\n'
       '        with torch.no_grad() if not model.training else torch.enable_grad():\n'
       '            out = vision_enc(pixel_values=batch_pixels)')

NEW = ('with torch.no_grad() if not model.training else torch.enable_grad():\n'
       '            out = model.vision_model(pixel_values=batch_pixels)')

count = 0
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    src18 = "".join(nb["cells"][18]["source"])
    new_src = src18.replace(OLD, NEW)
    if new_src != src18:
        lines = new_src.split("\n")
        lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        nb["cells"][18]["source"] = lines
        count += 1
        print(f"  Fixed: {name}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"\nTotal: {count}")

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
    # Verify
    src18 = "".join(nb["cells"][18]["source"])
    has_bypass = "vision_enc = model.vision_model.module" in src18
    has_dp = "DataParallel" in src18
    print(f"  {name}: bypass_removed={not has_bypass} DataParallel={has_dp}")
