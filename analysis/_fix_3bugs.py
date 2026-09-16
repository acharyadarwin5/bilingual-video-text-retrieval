# -*- coding: utf-8 -*-
"""Fix 3 bugs in NB2a + NB2b:
1. iloc[b] needs int(b) — numpy int not accepted
2. AttentionPooling not defined in NB2b (only in NB2a methods)
3. total_mem → total_memory in GPU setup
"""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

# Learnable aggregation class (defined inline in train_and_eval so it's always available)
LEARNABLE_AGG = """\
class _LearnableAgg(nn.Module):
    def __init__(self, d_model, n_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
    def forward(self, frame_embs, **kw):
        out, _ = self.attn(frame_embs, frame_embs, frame_embs)
        return self.norm(out.mean(dim=1))"""

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # ── Fix 1: GPU setup cell (cell 4) — total_mem → total_memory ──
    src4 = "".join(nb["cells"][4]["source"]) if isinstance(nb["cells"][4]["source"], list) else nb["cells"][4]["source"]
    if "total_mem" in src4 and "total_memory" not in src4:
        src4 = src4.replace("total_mem", "total_memory")
        lines = src4.split("\n")
        lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        nb["cells"][4]["source"] = lines
        print(f"  Fixed total_mem in {name}")

    # ── Fix 2: train_and_eval cell (cell 18) — add _LearnableAgg + int(b) ──
    src18 = "".join(nb["cells"][18]["source"]) if isinstance(nb["cells"][18]["source"], list) else nb["cells"][18]["source"]

    # Add _LearnableAgg class inside train_and_eval (right after imports)
    if "_LearnableAgg" not in src18:
        src18 = src18.replace(
            "    sep = \"=\" * 60",
            "    " + LEARNABLE_AGG.replace("\n", "\n    ") + "\n\n    sep = \"=\" * 60"
        )

    # Fix AttentionPooling → _LearnableAgg
    src18 = src18.replace("agg = AttentionPooling(D).to(DEVICE)", "agg = _LearnableAgg(D).to(DEVICE)")

    # Fix int(b) for iloc
    src18 = src18.replace(
        "batch_video_names = [master_valid.iloc[b][\"video_filename\"] for b in batch_idx]",
        "batch_video_names = [master_valid.iloc[int(b)][\"video_filename\"] for b in batch_idx]"
    )

    lines = src18.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][18]["source"] = lines

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Updated {name}")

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

print("\nDone!")
