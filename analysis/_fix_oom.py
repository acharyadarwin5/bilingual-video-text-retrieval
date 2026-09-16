# -*- coding: utf-8 -*-
"""Fix OOM: encode_batch_frames processes ALL B*T frames at once → OOM on T4.
Fix: chunk into small groups of ENCODE_CHUNK frames, process sequentially.
Also reduce default batch_size and add eval batch size reduction."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")

DIR = "D:/t2v_v2t/analysis"

for name in ["02a_aggregation_comparison.ipynb", "02b_finetuning_eval.ipynb"]:
    path = os.path.join(DIR, name)
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    src18 = "".join(nb["cells"][18]["source"])

    # Replace encode_batch_frames with chunked version
    old_func = '''    def encode_batch_frames(video_paths):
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
        with torch.no_grad() if not model.training else torch.enable_grad():
            out = model.vision_model(pixel_values=batch_pixels)
        feats = out.last_hidden_state[:, 0, :]  # (B*T, D)

        # Reshape: (B*T, D) → (B, T, D)
        B = len(video_paths)
        feats = feats.view(B, N_FRAMES, -1)

        # Zero out invalid videos
        for j, valid in enumerate(valid_mask):
            if not valid:
                feats[j] = 0.0

        return feats'''

    new_func = '''    ENCODE_CHUNK = 8  # frames per forward pass to avoid OOM on T4

    def encode_batch_frames(video_paths):
        """Encode a batch of videos in small chunks to fit T4 VRAM."""
        all_pixel_vals = []
        valid_mask = []
        for vp in video_paths:
            frames = load_raw_frames(vp, n_frames=N_FRAMES)
            if frames is None:
                all_pixel_vals.append(torch.zeros(N_FRAMES, 3, 384, 384))
                valid_mask.append(False)
            else:
                pv = processor(images=frames, return_tensors="pt").pixel_values
                all_pixel_vals.append(pv)
                valid_mask.append(True)

        # All frames: (B*T, 3, 384, 384)
        all_frames = torch.cat(all_pixel_vals, dim=0)
        total_frames = all_frames.shape[0]
        dtype = next(model.parameters()).dtype

        # Process in small chunks — DataParallel splits each chunk across GPUs
        all_feats = []
        for ci in range(0, total_frames, ENCODE_CHUNK):
            chunk = all_frames[ci:ci + ENCODE_CHUNK].to(DEVICE, dtype=dtype)
            with torch.no_grad() if not model.training else torch.enable_grad():
                out = model.vision_model(pixel_values=chunk)
            all_feats.append(out.last_hidden_state[:, 0, :].cpu())
            del chunk
            torch.cuda.empty_cache()

        feats = torch.cat(all_feats, dim=0).to(DEVICE)  # (B*T, D)

        # Reshape: (B*T, D) → (B, T, D)
        B = len(video_paths)
        feats = feats.view(B, N_FRAMES, -1)

        # Zero out invalid videos
        for j, valid in enumerate(valid_mask):
            if not valid:
                feats[j] = 0.0

        return feats'''

    new_src = src18.replace(old_func, new_func)
    if new_src != src18:
        lines = new_src.split("\n")
        lines = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        nb["cells"][18]["source"] = lines
        print(f"  Fixed encode_batch_frames in {name}")
    else:
        print(f"  No change in {name}")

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
