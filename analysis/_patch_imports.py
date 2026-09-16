# -*- coding: utf-8 -*-
"""Fix imports in both notebooks: add a comprehensive imports cell at the very top."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

IMPORTS_CELL = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# === ALL IMPORTS ===\n",
        "import os\n",
        "import sys\n",
        "import json\n",
        "import time\n",
        "import glob\n",
        "import random\n",
        "import warnings\n",
        "warnings.filterwarnings('ignore')\n",
        "\n",
        "import numpy as np\n",
        "import pandas as pd\n",
        "\n",
        "import torch\n",
        "import torch.nn as nn\n",
        "import torch.nn.functional as F\n",
        "\n",
        "from tqdm.auto import tqdm\n",
        "from datetime import timedelta\n",
        "\n",
        "print('Core imports OK: os, sys, json, time, glob, numpy, pandas, torch, tqdm')",
    ],
}


def load_nb(name):
    p = os.path.join(DIR, name)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f), p

def save_nb(nb, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)


for name in ["01_eda_embeddings_baselines.ipynb", "02_aggregation_finetuning_eval.ipynb"]:
    print(f"=== PATCHING {name} ===")
    nb, path = load_nb(name)

    # Find the first code cell
    first_code = None
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            first_code = i
            break

    if first_code is not None:
        # Check if os is already imported in first code cell
        src = "".join(nb["cells"][first_code]["source"]) if isinstance(nb["cells"][first_code]["source"], list) else nb["cells"][first_code]["source"]
        if "import os" in src:
            # Already has os import -- insert BEFORE this cell
            nb["cells"].insert(first_code, IMPORTS_CELL)
            print(f"  Inserted imports cell BEFORE existing cell {first_code}")
        else:
            # Insert as the very first cell
            nb["cells"].insert(0, IMPORTS_CELL)
            print(f"  Inserted imports cell as cell 0")
    
    # Remove duplicate torch/tqdm imports from later cells (they're now in cell 0)
    # We won't remove them -- having duplicate imports is harmless and safer
    
    save_nb(nb, path)
    print(f"  Saved: {path}")

# === VALIDATE ===
print("\n=== VALIDATING ===")
for name in ["01_eda_embeddings_baselines.ipynb", "02_aggregation_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    errors = 0
    for idx, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        lines = [l for l in src.splitlines() if not l.strip().startswith(("%", "!"))]
        stripped = "\n".join(lines)
        try:
            compile(stripped, f"{name}_cell{idx}", "exec")
        except SyntaxError as e:
            errors += 1
            print(f"  SYNTAX ERROR {name} cell {idx}: {e}")
    if errors == 0:
        print(f"  {name}: all code cells PASS syntax check")
    else:
        print(f"  {name}: {errors} SYNTAX ERRORS")

# Show the first few cells of each notebook to confirm
print("\n=== VERIFICATION ===")
for name in ["01_eda_embeddings_baselines.ipynb", "02_aggregation_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    print(f"\n--- {name} first 4 code cells ---")
    count = 0
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            print(f"  Cell {i}: {src[:200]}")
            count += 1
            if count >= 4:
                break
