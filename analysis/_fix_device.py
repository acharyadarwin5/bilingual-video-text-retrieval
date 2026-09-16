# -*- coding: utf-8 -*-
"""Fix device mismatch: processor().to(DEVICE) doesn't work on SiglipImageProcessor.
Must explicitly move pixel_values to DEVICE."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

OLD_ENCODE = '            inputs = processor(images=frames, return_tensors="pt").to(DEVICE)'
NEW_ENCODE = '            inputs = {k: v.to(DEVICE) for k, v in processor(images=frames, return_tensors="pt").items()}'

OLD_ENCODE2 = '        inputs = processor(images=frames, return_tensors="pt").to(DEVICE)'
NEW_ENCODE2 = '        inputs = {k: v.to(DEVICE) for k, v in processor(images=frames, return_tensors="pt").items()}'

count = 0
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        new_src = src.replace(OLD_ENCODE, NEW_ENCODE).replace(OLD_ENCODE2, NEW_ENCODE2)
        if new_src != src:
            cnt = src.count("processor(images=frames")
            lines = new_src.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            nb["cells"][idx]["source"] = lines
            count += cnt
            print(f"  Fixed {cnt} occurrence(s) in {name} cell {idx}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"\nTotal fixes: {count}")

# Validate
print("\n=== VALIDATING ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    errors = 0
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        lines_code = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
        stripped = "\n".join(lines_code)
        try:
            compile(stripped, f"{name}_cell{idx}", "exec")
        except SyntaxError as e:
            errors += 1
            print(f"  SYNTAX ERROR {name} cell {idx}: {e}")
    if errors == 0:
        print(f"  {name}: ALL PASS")

# Verify no old pattern remains
print("\n=== VERIFY ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if 'processor(images=frames, return_tensors="pt").to(DEVICE)' in src:
            print(f"  OLD pattern still in {name} cell {idx}!")
    print(f"  {name}: checked")
