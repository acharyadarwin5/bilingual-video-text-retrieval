# -*- coding: utf-8 -*-
"""Fix: LoRALinear.frozen stays float32 but input is float16 → dtype mismatch.
Fix: also change torch_dtype to dtype in model loading."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

OLD_APPLY = '''def apply_lora(model, rank=16):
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

NEW_APPLY = '''def apply_lora(model, rank=16):
    """Apply LoRA to q, v projections in vision and text encoders."""
    count = 0
    target_device = next(model.parameters()).device
    target_dtype = next(model.parameters()).dtype
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if any(k in name for k in ["q_proj", "v_proj", "query", "value"]):
                lora = LoRALinear(module.in_features, module.out_features, rank=rank)
                lora.frozen.weight.data.copy_(module.weight.data.to(target_dtype))
                if module.bias is not None:
                    lora.frozen.bias = nn.Parameter(module.bias.data.clone().to(target_dtype))
                    lora.frozen.bias.requires_grad = False
                lora = lora.to(device=target_device, dtype=target_dtype)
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
            print(f"  Fixed apply_lora dtype in {name} cell {idx}")

        # Fix torch_dtype → dtype
        new_src2 = nb["cells"][idx]["source"]
        src_str = "".join(new_src2) if isinstance(new_src2, list) else new_src2
        if "torch_dtype=torch.float16" in src_str:
            src_str = src_str.replace("torch_dtype=torch.float16", "dtype=torch.float16")
            lines = src_str.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            nb["cells"][idx]["source"] = lines
            print(f"  Fixed torch_dtype→dtype in {name} cell {idx}")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"\nTotal apply_lora fixes: {count}")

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
print("\n=== VERIFY ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "target_dtype" in src:
            print(f"  {name}: target_dtype PRESENT in cell {idx}")
        if "torch_dtype" in src:
            print(f"  WARNING: torch_dtype still in {name} cell {idx}")
        if "dtype=torch.float16" in src:
            print(f"  {name}: dtype=float16 PRESENT in cell {idx}")
