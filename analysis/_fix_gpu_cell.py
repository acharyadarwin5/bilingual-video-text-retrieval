# -*- coding: utf-8 -*-
"""Update GPU cell to show single-GPU info."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

GPU_SETUP = [
    'n_gpus = torch.cuda.device_count()\n',
    'if n_gpus > 0:\n',
    '    gpu_name = torch.cuda.get_device_name(0)\n',
    '    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9\n',
    '    DEVICE   = torch.device("cuda:0")\n',
    'else:\n',
    '    gpu_name = "CPU"; vram_gb = 0; DEVICE = torch.device("cpu")\n',
    'print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f}GB | {n_gpus} GPU(s) available (using 1)")\n',
    'if vram_gb == 0:\n',
    '    print("WARNING: No GPU detected.")'
]

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    nb["cells"][4]["source"] = GPU_SETUP
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"Updated: {name}")
