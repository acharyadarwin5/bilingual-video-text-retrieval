# -*- coding: utf-8 -*-
"""Fix: deepcopy to GPU1 loses float16 dtype. Force .to(dtype=float16)."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        # Fix deepcopy line to also cast dtype
        old = 'model_gpu1 = copy.deepcopy(model.vision_model).to(torch.device("cuda:1"))'
        new = 'model_gpu1 = copy.deepcopy(model.vision_model).to(device=torch.device("cuda:1"), dtype=torch.float16)'
        new_src = src.replace(old, new)
        if new_src != src:
            lines = new_src.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            nb["cells"][idx]["source"] = lines
            print(f"  Fixed deepcopy dtype in {name} cell {idx}")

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
