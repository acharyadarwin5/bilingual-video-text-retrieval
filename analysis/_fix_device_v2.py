# -*- coding: utf-8 -*-
"""Fix device error: use explicit pixel_values extraction instead of .items() dict comprehension."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

# Replace ALL processor patterns with explicit pixel_values extraction
REPLACEMENTS = [
    # Pattern in encode_raw_frames
    ('inputs = {k: v.to(DEVICE) for k, v in processor(images=frames, return_tensors="pt").items()}\n'
     '            with torch.no_grad():\n'
     '                out = model.vision_model(**inputs)\n'
     '            feats = out.last_hidden_state[:, 0, :]',
     'pixel_vals = processor(images=frames, return_tensors="pt").pixel_values.to(DEVICE)\n'
     '            with torch.no_grad():\n'
     '                out = model.vision_model(pixel_values=pixel_vals)\n'
     '            feats = out.last_hidden_state[:, 0, :]'),
    # Pattern in encode_batch_frames
    ('inputs = {k: v.to(DEVICE) for k, v in processor(images=frames, return_tensors="pt").items()}\n'
     '                with torch.no_grad():\n'
     '                    out = model.vision_model(**inputs)\n'
     '                feats = out.last_hidden_state[:, 0, :]',
     'pixel_vals = processor(images=frames, return_tensors="pt").pixel_values.to(DEVICE)\n'
     '                with torch.no_grad():\n'
     '                    out = model.vision_model(pixel_values=pixel_vals)\n'
     '                feats = out.last_hidden_state[:, 0, :]'),
]

count = 0
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        new_src = src
        for old, new in REPLACEMENTS:
            new_src = new_src.replace(old, new)
        if new_src != src:
            cnt = src.count("pixel_values") - new_src.count("pixel_values") + new_src.count("pixel_values") - src.count("pixel_values")
            lines = new_src.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            nb["cells"][idx]["source"] = lines
            count += 1
            print(f"  Fixed {name} cell {idx}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"\nTotal cells fixed: {count}")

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
        if "for k, v in processor" in src:
            print(f"  OLD pattern STILL in {name} cell {idx}!")
        if "model.vision_model(**inputs)" in src:
            print(f"  OLD **inputs STILL in {name} cell {idx}!")
    print(f"  {name}: checked")
