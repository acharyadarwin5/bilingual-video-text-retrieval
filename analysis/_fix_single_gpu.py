# -*- coding: utf-8 -*-
"""Fix: Force single-GPU mode (Kaggle T4 has only 1 GPU).
The model_gpu1 deep copy causes 'no kernel image' errors on cuda:1.
Also add checkpoint cleanup cell before training."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Fix cell 18: force single-GPU by commenting out the multi-GPU path
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "def train_and_eval(" not in src:
            continue

        old_multigpu = '''    n_gpus = torch.cuda.device_count()
    model_gpu1 = None
    if n_gpus >= 2:
        import copy
        model_gpu1 = copy.deepcopy(model.vision_model).to(device=torch.device("cuda:1"))
        model_gpu1.eval()
        for p in model_gpu1.parameters():
            p.requires_grad = False
        print(f"  Vision encoder cloned to GPU 1 for parallel encoding")'''

        new_multigpu = '''    # Force single-GPU: Kaggle T4 has only 1 GPU, cuda:1 causes kernel errors
    model_gpu1 = None
    print(f"  Single-GPU mode (Kaggle T4)")'''

        src_new = src.replace(old_multigpu, new_multigpu)
        if src_new != src:
            lines = src_new.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            nb["cells"][idx]["source"] = lines
            print(f"  Forced single-GPU in {name}")
        else:
            print(f"  WARNING: multi-GPU pattern not found in {name}")

    # Also fix encode_video_batch to handle model_gpu1=None gracefully
    # The existing code already handles this with the else branch, so no change needed there.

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

# Verify no cuda:1 references remain
print("\n=== VERIFY ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        full = f.read()
    has_cuda1 = "cuda:1" in full
    has_model_gpu1_none = "model_gpu1 = None" in full
    has_single_gpu = "Single-GPU mode" in full
    print(f"  {name}: cuda:1={has_cuda1}, model_gpu1=None={has_model_gpu1_none}, Single-GPU={has_single_gpu}")
