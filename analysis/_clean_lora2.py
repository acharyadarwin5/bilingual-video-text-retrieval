# -*- coding: utf-8 -*-
"""Fix cell 14: remove LoRA rank, fix lr."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Rebuild cell 14 from scratch
    nb["cells"][14]["source"] = [
        "def compute_training_config(vram_gb, remaining_hrs, n_train_samples):\n",
        "    \"\"\"Dynamic config based on GPU and time budget.\"\"\"\n",
        "    config = {}\n",
        "    \n",
        "    # precision\n",
        "    if vram_gb >= 16:\n",
        '        config["dtype"] = torch.float16\n',
        '        config["amp"] = True\n',
        "    elif vram_gb >= 12:\n",
        '        config["dtype"] = torch.bfloat16\n',
        '        config["amp"] = True\n',
        "    else:\n",
        '        config["dtype"] = torch.float32\n',
        '        config["amp"] = False\n',
        "    \n",
        "    # batch size — conservative for full fine-tuning with grad\n",
        "    config[\"batch_size\"] = 4\n",
        "    \n",
        "    # learning rate — full fine-tuning uses lower lr\n",
        '    config["lr"] = 5e-5\n',
        "    \n",
        "    # epochs (based on remaining time)\n",
        "    time_per_epoch = n_train_samples / config[\"batch_size\"] * 0.5\n",
        '    max_epochs = int(remaining_hrs * 3600 / time_per_epoch) if time_per_epoch > 0 else 1\n',
        '    config["epochs"] = max(1, min(max_epochs, 20))\n',
        "    \n",
        '    config["grad_accum"] = max(1, 32 // config["batch_size"])\n',
        "    \n",
        "    return config\n",
        "\n",
        "n_train = len(master_valid[master_valid[\"video_filename\"].isin(\n",
        "    [f for f in frame_ids if f in set(master_valid[\"video_filename\"])])])\n",
        "\n",
        "config = compute_training_config(vram_gb, remaining_hours(), n_train)\n",
        'print("=" * 60)\n',
        'print("TRAINING CONFIGURATION (dynamic)")\n',
        'print("=" * 60)\n',
        "for k, v in config.items():\n",
        '    print(f"  {k:15s}: {v}")\n',
        'print(f"  n_train       : {n_train}")\n',
        'print(f"  remaining hrs : {remaining_hours():.2f}")\n',
        'time_report("config")\n'
    ]

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Fixed cell 14: {name}")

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
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        full = f.read()
    print(f"  {name}: lora_rank refs = {full.count('lora_rank')}")
