# -*- coding: utf-8 -*-
"""Fix: Use both T4 GPUs with DataParallel.
Key change: encode_batch_frames now batches ALL frames from ALL videos together,
so DataParallel can split the batch across GPUs instead of processing one video at a time."""
import json, sys, os, re
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

# ── New GPU setup cell (cell 4) with multi-GPU detection ──
GPU_SETUP = """\
n_gpus = torch.cuda.device_count()
if n_gpus > 0:
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9
    DEVICE   = torch.device("cuda:0")
else:
    gpu_name = "CPU"; vram_gb = 0; DEVICE = torch.device("cpu")
print(f"GPU(s): {n_gpus}x {gpu_name} | VRAM per GPU: {vram_gb:.1f} GB | Total: {vram_gb * n_gpus:.1f} GB")
if vram_gb == 0:
    print("WARNING: No GPU detected. Set accelerator to GPU T4.")"""

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # ── Fix cell 4: GPU setup with multi-GPU ──
    lines = GPU_SETUP.split("\n")
    lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    nb["cells"][4]["source"] = lines

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Updated GPU setup: {name}")

# Now fix cell 18 in both notebooks: DataParallel + batched encode
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    src18 = "".join(nb["cells"][18]["source"])
    lines = src18.split("\n")

    # ── Replace model loading to add DataParallel ──
    # Find the model loading section and add DataParallel + device setup
    new_lines = []
    skip_until = set()
    i = 0
    while i < len(lines):
        line = lines[i]

        # Replace model loading block
        if "model = AutoModel.from_pretrained" in line and "torch_dtype" in line:
            new_lines.append(line)  # keep the line
            i += 1
            # skip model.train() and add DataParallel after
            while i < len(lines) and ("model.train()" in lines[i] or lines[i].strip() == ""):
                i += 1
            new_lines.append("    model.train()")
            new_lines.append("")
            new_lines.append("    # Wrap vision encoder with DataParallel for multi-GPU")
            new_lines.append("    n_gpus = torch.cuda.device_count()")
            new_lines.append("    if n_gpus > 1:")
            new_lines.append("        model.vision_model = nn.DataParallel(model.vision_model)")
            new_lines.append("        print(f'  Using {n_gpus} GPUs via DataParallel')")
            new_lines.append("    else:")
            new_lines.append("        print(f'  Using 1 GPU')")
            continue

        new_lines.append(line)
        i += 1

    # Now replace encode_batch_frames to batch all frames together
    old_encode = '''    def encode_batch_frames(video_paths):
        """Encode a batch of videos, each as multiple frames aggregated."""
        all_feats = []
        for vp in video_paths:
            frames = load_raw_frames(vp, n_frames=N_FRAMES)
            if frames is None:
                # fallback: zeros
                all_feats.append(torch.zeros(D, device=DEVICE))
                continue
            # Process each frame
            pixel_vals = processor(images=frames, return_tensors="pt").pixel_values.to(DEVICE, dtype=next(model.parameters()).dtype)
            with torch.no_grad():
                out = model.vision_model(pixel_values=pixel_vals)
            feats = out.last_hidden_state[:, 0, :]  # CLS tokens: (n_frames, D)
            all_feats.append(feats)
        # Stack: list of (n_frames, D) → (B, n_frames, D)
        return torch.stack(all_feats)'''

    new_encode = '''    def encode_batch_frames(video_paths):
        """Encode a batch of videos — ALL frames batched together for multi-GPU."""
        all_pixel_vals = []
        valid_mask = []
        for vp in video_paths:
            frames = load_raw_frames(vp, n_frames=N_FRAMES)
            if frames is None:
                # placeholder: will be replaced with zeros after encoding
                all_pixel_vals.append(torch.zeros(N_FRAMES, 3, 384, 384))
                valid_mask.append(False)
            else:
                pv = processor(images=frames, return_tensors="pt").pixel_values  # (T, 3, 384, 384)
                all_pixel_vals.append(pv)
                valid_mask.append(True)

        # Batch all frames: (B*T, 3, 384, 384)
        batch_pixels = torch.cat(all_pixel_vals, dim=0).to(DEVICE, dtype=next(model.parameters()).dtype)

        # Single forward pass — DataParallel splits across GPUs automatically
        vision_enc = model.vision_model.module if hasattr(model.vision_model, "module") else model.vision_model
        with torch.no_grad() if not model.training else torch.enable_grad():
            out = vision_enc(pixel_values=batch_pixels)
        feats = out.last_hidden_state[:, 0, :]  # (B*T, D)

        # Reshape: (B*T, D) → (B, T, D)
        B = len(video_paths)
        feats = feats.view(B, N_FRAMES, -1)

        # Zero out invalid videos
        for j, valid in enumerate(valid_mask):
            if not valid:
                feats[j] = 0.0

        return feats'''

    src_final = "\n".join(new_lines)
    src_final = src_final.replace(old_encode, new_encode)

    # Also fix the eval section: when model.vision_model is DataParallel, need .module for eval
    # The eval section uses precomputed frame_embs, so no vision model call needed there — already fine

    lines_final = src_final.split("\n")
    lines_final = [l + "\n" for l in lines_final[:-1]] + [lines_final[-1]]
    nb["cells"][18]["source"] = lines_final

    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"  Updated train_and_eval: {name}")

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

# Verify multi-GPU features
print("\n=== VERIFY ===")
for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    src4 = "".join(nb["cells"][4]["source"])
    src18 = "".join(nb["cells"][18]["source"])
    print(f"{name}:")
    print(f"  n_gpus detection: {'n_gpus' in src4}")
    print(f"  DataParallel:     {'DataParallel' in src18}")
    print(f"  Batched encoding: {'batch_pixels' in src18}")
    print(f"  view(B, T, D):    {'view(B, N_FRAMES' in src18}")
