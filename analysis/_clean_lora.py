# -*- coding: utf-8 -*-
"""Clean up dead LoRA code from cells 14 and 17."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Cell 14: remove lora_rank config, simplify lr
    src14 = "".join(nb["cells"][14]["source"])
    # Remove the lora_rank block
    src14 = src14.replace(
        "    # LoRA rank\n    if vram_gb >= 15:\n        config[\"lora_rank\"] = 32\n    elif vram_gb >= 10:\n        config[\"lora_rank\"] = 16\n    else:\n        config[\"lora_rank\"] = 8\n    config[\"lr\"] = 1e-4 if config[\"lora_rank\"] >= 16 else 5e-5",
        "    config[\"lr\"] = 1e-4"
    )
    lines14 = src14.split("\n")
    lines14 = [l + "\n" for l in lines14[:-1]] + [lines14[-1]]
    nb["cells"][14]["source"] = lines14

    # Cell 17: replace with just count_params
    nb["cells"][17]["source"] = [
        "def count_params(model):\n",
        "    total = sum(p.numel() for p in model.parameters())\n",
        "    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)\n",
        "    return total, trainable"
    ]

    # Cell 16: clean lora reference
    src16 = "".join(nb["cells"][16]["source"])
    src16 = src16.replace("always run at least the best frozen method + LoRA", "always run at least the best frozen method")
    lines16 = src16.split("\n")
    lines16 = [l + "\n" for l in lines16[:-1]] + [lines16[-1]]
    nb["cells"][16]["source"] = lines16

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Cleaned: {name}")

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

# Final verify
print("\n=== FINAL VERIFY ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        full = f.read()
    lora_count = full.lower().count("lora")
    print(f"  {name}: LoRA refs remaining = {lora_count}")
