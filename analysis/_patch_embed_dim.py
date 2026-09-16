# -*- coding: utf-8 -*-
"""Fix vision_embed_dim/text_embed_dim attribute error in both notebooks."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

OLD_LINES = [
    '    vision_dim     = siglip2.vision_embed_dim  # 1152\n',
    '    text_dim       = siglip2.text_embed_dim    # 1152\n',
    '    print(f"Vision dim: {vision_dim} | Text dim: {text_dim}")\n',
]

NEW_LINES = [
    '    # get embed dims from model config (official HF method)\n',
    '    vision_dim = siglip2.config.vision_config.hidden_size\n',
    '    text_dim   = siglip2.config.text_config.hidden_size\n',
    '    print(f"Vision dim: {vision_dim} | Text dim: {text_dim}")\n',
]

for name in ["01_eda_embeddings_baselines.ipynb", "02_aggregation_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    
    fixed = False
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src_lines = c["source"] if isinstance(c["source"], list) else [c["source"]]
        for j, line in enumerate(src_lines):
            if "vision_embed_dim" in line:
                # Replace the 3-line block
                for k in range(len(NEW_LINES)):
                    if j + k < len(src_lines):
                        src_lines[j + k] = NEW_LINES[k]
                nb["cells"][i]["source"] = src_lines
                fixed = True
                print(f"  {name} cell {i}: fixed vision_embed_dim -> config.vision_config.hidden_size")
                break
        if fixed:
            break
    
    if not fixed:
        print(f"  {name}: vision_embed_dim not found (already fixed?)")
    
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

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
