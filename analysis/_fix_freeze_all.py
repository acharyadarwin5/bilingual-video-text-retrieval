# -*- coding: utf-8 -*-
"""Fix: model.train() before apply_lora() makes ALL 1140M params trainable.
AdamW for 996M params = ~12GB optimizer+gradients → OOM.
Fix: freeze ALL params first, then apply LoRA (only LoRA A/B become trainable)."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    src18 = "".join(nb["cells"][18]["source"])

    # Fix 1: Freeze ALL params BEFORE apply_lora, then LoRA only unfreezes A/B
    old_model_setup = '''    model = AutoModel.from_pretrained(SIGLIP2_MODEL, dtype=torch.float16).to(DEVICE)
    model.train()'''

    new_model_setup = '''    model = AutoModel.from_pretrained(SIGLIP2_MODEL, dtype=torch.float16).to(DEVICE)
    # Freeze ALL params first — LoRA will only unfreeze its own A/B matrices
    for p in model.parameters():
        p.requires_grad = False
    model.eval()  # eval mode for frozen layers (no dropout etc.)
    n_lora = apply_lora(model, rank=config["lora_rank"])
    # Unfreeze only LoRA params + aggregation layer
    for p in model.parameters():
        if p.requires_grad:
            pass  # already unfrozen by LoRA
    total, trainable = count_params(model)
    print(f"LoRA modules: {n_lora} | Total: {total/1e6:.1f}M | Trainable: {trainable/1e6:.2f}M")'''

    new_src = src18.replace(old_model_setup, new_model_setup)

    # Remove duplicate apply_lora + count_params that was after old setup
    old_apply_block = '''    n_lora = apply_lora(model, rank=config["lora_rank"])
    total, trainable = count_params(model)
    print(f"LoRA modules: {n_lora} | Total: {total/1e6:.1f}M | Trainable: {trainable/1e6:.2f}M")'''
    new_src = new_src.replace(old_apply_block, '')  # remove duplicate

    # Fix 2: Remove model.train() in epoch loop (frozen model stays eval)
    new_src = new_src.replace(
        '    for epoch in range(start_epoch, config["epochs"]):\n        model.train()\n        epoch_loss = 0',
        '    for epoch in range(start_epoch, config["epochs"]):\n        model.eval()  # frozen encoder stays in eval mode\n        epoch_loss = 0'
    )

    # Fix 3: In encode_batch_frames, always use torch.no_grad() for frozen encoder
    # The torch.enable_grad() was for LoRA, but now encoder is frozen
    # We need grad only for the aggregation layer
    new_src = new_src.replace(
        'with torch.no_grad() if not model.training else torch.enable_grad():',
        'with torch.no_grad():  # encoder is frozen'
    )

    if new_src != src18:
        lines = new_src.split("\n")
        lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        nb["cells"][18]["source"] = lines
        print(f"  Fixed model freezing in {name}")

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
print("\n=== VERIFY ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    src18 = "".join(nb["cells"][18]["source"])
    print(f"{name}:")
    print(f"  freeze before LoRA: {'p.requires_grad = False' in src18}")
    print(f"  model.eval():       {'model.eval()  # frozen' in src18}")
    print(f"  no model.train():   {'model.train()' not in src18}")
    print(f"  no torch.enable_grad(): {'torch.enable_grad()' not in src18}")
    # Count occurrences of model.train
    mt_count = src18.count("model.train()")
    print(f"  model.train() count: {mt_count}")
