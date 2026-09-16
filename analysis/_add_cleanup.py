# -*- coding: utf-8 -*-
"""Add stale checkpoint/log cleanup at the start of the dispatch cell (cell 19)."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

CLEANUP_CODE = '''# Clean stale checkpoints/logs from previous broken runs
import glob as _glob
CKPT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
for _f in _glob.glob(os.path.join(CKPT_DIR, "*.pt")):
    os.remove(_f)
    print(f"  Removed stale checkpoint: {_f}")
for _f in _glob.glob(os.path.join(OUTPUT_DIR, "train_log_*.csv")):
    os.remove(_f)
    print(f"  Removed stale log: {_f}")
print("  Stale files cleaned. Starting fresh.")
'''

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        if "# -- run fine-tuning configs --" in src:
            # Prepend cleanup code
            lines = CLEANUP_CODE.split("\n")
            lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
            existing = nb["cells"][idx]["source"]
            nb["cells"][idx]["source"] = lines + existing
            print(f"  Added cleanup to {name} cell {idx}")
            break

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

# Validate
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
