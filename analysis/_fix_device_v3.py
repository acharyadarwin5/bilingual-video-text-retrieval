# -*- coding: utf-8 -*-
"""Brute-force replace ALL processor/to(DEVICE)/vision_model patterns."""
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
        new_src = src

        # Replace ANY line that does processor(...).to(DEVICE) or {k: v.to...processor}
        # with explicit pixel_values
        import re

        # Pattern: inputs = {k: v.to(DEVICE) for k, v in processor(images=frames, return_tensors="pt").items()}
        new_src = re.sub(
            r'inputs\s*=\s*\{k:\s*v\.to\(DEVICE\)\s+for\s+k,\s*v\s+in\s+processor\(images=frames,\s*return_tensors="pt"\)\.items\(\)\}',
            'pixel_vals = processor(images=frames, return_tensors="pt").pixel_values.to(DEVICE)',
            new_src
        )

        # Pattern: out = model.vision_model(**inputs)
        new_src = new_src.replace("out = model.vision_model(**inputs)", "out = model.vision_model(pixel_values=pixel_vals)")

        if new_src != src:
            lines = new_src.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            nb["cells"][idx]["source"] = lines
            print(f"  Fixed {name} cell {idx}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

# Verify
print("\n=== VERIFY ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        for bad in ["for k, v in processor", "**inputs)", "**inputs ]"]:
            if bad in src:
                print(f"  STILL HAS '{bad}' in {name} cell {idx}")
        if "pixel_values=pixel_vals" in src or "pixel_vals" in src:
            print(f"  OK {name} cell {idx}: uses pixel_vals")

# Syntax check
print("\n=== SYNTAX ===")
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
