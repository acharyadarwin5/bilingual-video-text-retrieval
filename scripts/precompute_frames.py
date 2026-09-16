"""
precompute_frames.py — Pre-extracts 8 frames (224x224 uint8) for all videos into a single ~980 MB cache file.
Run ONCE on remote PC:
    python precompute_frames.py
"""
import os, glob, time, sys
import numpy as np
import torch
from tqdm import tqdm

VIDEO_DIR  = "/home/sure/avs/hf_data/unique_videos"
CACHE_FILE = "/home/sure/avs/hf_data/frames_cache_8x224.pt"
N_FRAMES   = 8

if not os.path.exists(VIDEO_DIR):
    if os.path.exists("./unique_videos"):
        VIDEO_DIR = "./unique_videos"
        CACHE_FILE = "./frames_cache_8x224.pt"
    else:
        print(f"Error: VIDEO_DIR not found: {VIDEO_DIR}")
        sys.exit(1)

print(f"VIDEO_DIR : {VIDEO_DIR}")
print(f"CACHE_FILE: {CACHE_FILE}")

vfiles = sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4")))
print(f"Found {len(vfiles)} mp4 videos.")
if not vfiles:
    print("No videos found. Check path!")
    sys.exit(1)

import cv2
try:
    from decord import VideoReader, cpu as dcpu
    has_decord = True
    print("Using decord for fast decoding.")
except ImportError:
    has_decord = False
    print("decord not installed, using cv2.VideoCapture.")

cache = {}
t0 = time.time()

for vp in tqdm(vfiles, desc="Extracting frames (8 frames/vid)"):
    vn = os.path.basename(vp)
    frames = []
    if has_decord:
        try:
            vr = VideoReader(vp, ctx=dcpu(0))
            idx = np.linspace(0, len(vr) - 1, N_FRAMES, dtype=int)
            for f in vr.get_batch(idx).asnumpy():
                frames.append(cv2.resize(f, (224, 224)))
        except Exception:
            frames = []
    if not frames:
        cap = cv2.VideoCapture(vp)
        tot = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        idx = np.linspace(0, tot - 1, N_FRAMES, dtype=int)
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ret, f = cap.read()
            if not ret:
                f = np.zeros((224, 224, 3), dtype=np.uint8)
            else:
                f = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (224, 224))
            frames.append(f)
        cap.release()
    
    t = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
    cache[vn] = t

t1 = time.time()
print(f"Extraction complete in {t1 - t0:.1f}s ({(t1 - t0)/len(vfiles):.2f}s/vid).")

tmp_p = CACHE_FILE + ".tmp"
print(f"Saving to {CACHE_FILE}...")
torch.save(cache, tmp_p)
if os.path.exists(CACHE_FILE):
    os.remove(CACHE_FILE)
os.replace(tmp_p, CACHE_FILE)

sz_mb = os.path.getsize(CACHE_FILE) / 1e6
print(f"Done! Saved {len(cache)} video tensors to {CACHE_FILE} ({sz_mb:.1f} MB).")
