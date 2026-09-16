# -*- coding: utf-8 -*-
"""Fix LoRA device bug: LoRALinear is created on CPU, replaces CUDA modules."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

OLD_APPLY = '''def apply_lora(model, rank=16):
    """Apply LoRA to q, v projections in vision and text encoders."""
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if any(k in name for k in ["q_proj", "v_proj", "query", "value"]):
                lora = LoRALinear(module.in_features, module.out_features, rank=rank)
                lora.frozen.weight.data.copy_(module.weight.data)
                if module.bias is not None:
                    lora.frozen.bias = nn.Parameter(module.bias.data.clone())
                    lora.frozen.bias.requires_grad = False
                parent_name = ".".join(name.split(".")[:-1])
                parent = dict(model.named_modules())[parent_name] if parent_name else model
                setattr(parent, name.split(".")[-1], lora)
                count += 1
    return count'''

NEW_APPLY = '''def apply_lora(model, rank=16):
    """Apply LoRA to q, v projections in vision and text encoders."""
    count = 0
    target_device = next(model.parameters()).device
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if any(k in name for k in ["q_proj", "v_proj", "query", "value"]):
                lora = LoRALinear(module.in_features, module.out_features, rank=rank)
                lora.frozen.weight.data.copy_(module.weight.data)
                if module.bias is not None:
                    lora.frozen.bias = nn.Parameter(module.bias.data.clone())
                    lora.frozen.bias.requires_grad = False
                lora = lora.to(target_device)
                parent_name = ".".join(name.split(".")[:-1])
                parent = dict(model.named_modules())[parent_name] if parent_name else model
                setattr(parent, name.split(".")[-1], lora)
                count += 1
    return count'''

count = 0
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        new_src = src.replace(OLD_APPLY, NEW_APPLY)
        if new_src != src:
            lines = new_src.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            nb["cells"][idx]["source"] = lines
            count += 1
            print(f"  Fixed apply_lora in {name} cell {idx}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"\nTotal fixes: {count}")

# Also add model.half() to save VRAM + ensure consistency
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        # After model loading + .to(DEVICE), add .half() for VRAM savings
        new_src = src.replace(
            'model = AutoModel.from_pretrained(SIGLIP2_MODEL).to(DEVICE)\n    model.train()',
            'model = AutoModel.from_pretrained(SIGLIP2_MODEL, torch_dtype=torch.float16).to(DEVICE)\n    model.train()'
        )
        if new_src != src:
            lines = new_src.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            nb["cells"][idx]["source"] = lines
            print(f"  Added float16 in {name} cell {idx}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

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

# Verify fix
print("\n=== VERIFY ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "lora = lora.to(target_device)" in src:
            print(f"  {name}: apply_lora fix PRESENT")
        if "torch_dtype=torch.float16" in src:
            print(f"  {name}: float16 PRESENT")
        if "for k, v in processor" in src:
            print(f"  WARNING: old processor pattern STILL in {name} cell {idx}!")
