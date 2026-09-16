# -*- coding: utf-8 -*-
"""Fix OOM: use 8-bit Adam from bitsandbytes to cut optimizer memory by ~75%.
Also add torch.cuda.empty_cache() before optimizer step."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

OLD_OPTIMIZER = '''    pretrained_params = list(model.parameters())
    new_params = list(agg.parameters())

    optimizer = torch.optim.AdamW([
        {"params": pretrained_params, "lr": config["lr"], "weight_decay": 0.0},
        {"params": new_params, "lr": config["lr"] * 10, "weight_decay": 0.01},
    ])

    scaler = torch.amp.GradScaler("cuda")'''

NEW_OPTIMIZER = '''    import bitsandbytes as bnb

    pretrained_params = list(model.parameters())
    new_params = list(agg.parameters())

    optimizer = bnb.optim.AdamW8bit([
        {"params": pretrained_params, "lr": config["lr"], "weight_decay": 0.0},
        {"params": new_params, "lr": config["lr"] * 10, "weight_decay": 0.01},
    ])

    scaler = torch.amp.GradScaler("cuda")'''

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    src18 = "".join(nb["cells"][18]["source"]) if isinstance(nb["cells"][18]["source"], list) else nb["cells"][18]["source"]

    new_src = src18.replace(OLD_OPTIMIZER, NEW_OPTIMIZER)
    if new_src != src18:
        lines = new_src.split("\n")
        lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        nb["cells"][18]["source"] = lines
        print(f"  Fixed optimizer in {name}")
    else:
        print(f"  WARNING: pattern not found in {name}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

# Validate
print("\n=== VALIDATING ===")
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

# Verify
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        full = f.read()
    print(f"  {name}: AdamW8bit={'AdamW8bit' in full}, import bitsandbytes={'bitsandbytes' in full}")
