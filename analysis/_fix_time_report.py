# -*- coding: utf-8 -*-
"""Add missing start_time + time_report to cell 0 of both notebooks."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

START_TIME_BLOCK = """\
start_time = time.time()

def time_report(label):
    elapsed = time.time() - start_time
    h, rem = divmod(int(elapsed), 3600)
    m, s = divmod(rem, 60)
    print(f"[{label}] Elapsed: {h}h {m:02d}m {s:02d}s | Total: {elapsed/3600:.1f}h remaining {9 - elapsed/3600:.1f}h")"""

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    src0 = "".join(nb["cells"][0]["source"])
    if "time_report" in src0:
        print(f"  {name}: already has time_report, skipping")
        continue

    # Append after last import line
    src0 = src0.rstrip() + "\n\n" + START_TIME_BLOCK
    lines = src0.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][0]["source"] = lines

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Fixed: {name}")

# Validate
print("\n=== VALIDATING ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    errors = 0
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code": continue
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
