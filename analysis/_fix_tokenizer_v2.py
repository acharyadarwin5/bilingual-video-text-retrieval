# -*- coding: utf-8 -*-
"""Fix: pass **tokens to text model instead of explicitly accessing attention_mask.
This handles any tokenizer API differences across transformers versions."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    src18 = "".join(nb["cells"][18]["source"]) if isinstance(nb["cells"][18]["source"], list) else nb["cells"][18]["source"]

    # Fix encode_text_batch
    old_encode = '''    def encode_text_batch(captions):
        tokens = tok(captions, padding="max_length", max_length=64,
                     truncation=True, return_tensors="pt")
        input_ids = tokens["input_ids"].to(DEVICE)
        attention_mask = tokens["attention_mask"].to(DEVICE)
        out = model.text_model(input_ids=input_ids, attention_mask=attention_mask)
        return out.pooler_output'''

    new_encode = '''    def encode_text_batch(captions):
        tokens = tok(captions, padding="max_length", max_length=64,
                     truncation=True, return_tensors="pt")
        tokens = {k: v.to(DEVICE) for k, v in tokens.items()}
        out = model.text_model(**tokens)
        return out.pooler_output'''

    new_src = src18.replace(old_encode, new_encode)
    if new_src != src18:
        lines = new_src.split("\n")
        lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        nb["cells"][18]["source"] = lines
        print(f"  Fixed encode_text_batch in {name}")
    else:
        print(f"  No change needed in {name} (pattern not found)")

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
    src18 = "".join(nb["cells"][18]["source"]) if isinstance(nb["cells"][18]["source"], list) else nb["cells"][18]["source"]
    for line in src18.split("\n"):
        if "encode_text_batch" in line or "**tokens" in line or "attention_mask" in line:
            print(f"  {name}: {line.strip()[:100]}")
