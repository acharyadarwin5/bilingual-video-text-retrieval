---
name: kaggle
description: "Use when working with Kaggle: uploading notebooks, monitoring kernel runs, downloading outputs, managing datasets, checking Kaggle API credentials, or any Kaggle CLI operations. Covers the full lifecycle: push notebook -> check status -> poll logs -> download results."
allowed-tools: Bash Read Grep Glob
---

# Kaggle Skill

Kaggle notebook and dataset management for the video-text retrieval project.
Covers the full cycle: push, run, monitor, debug, download.

## Prerequisites

Kaggle CLI is installed (`kaggle --version`). Credentials in `~/.kaggle/kaggle.json`:
```json
{"username": "...", "key": "KGAT_..."}
```

## Core Commands

### Check Auth
```powershell
kaggle datasets list --mine --csv
kaggle kernels list --mine --csv
```

### Push & Run Notebook
```powershell
# 1. Create folder with notebook + kernel-metadata.json
# 2. Push (this also starts execution)
kaggle kernels push -p "path/to/notebook-folder"
```

kernel-metadata.json format:
```json
{
  "id": "username/kernel-slug",
  "title": "Kernel Title",
  "code_file": "notebook.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_internet": "true",
  "dataset_sources": ["owner/dataset-1", "owner/dataset-2"]
}
```

### Monitor Status
```powershell
kaggle kernels status username/kernel-slug
```

Statuses: `KernelWorkerStatus.RUNNING`, `KernelWorkerStatus.COMPLETE`, `KernelWorkerStatus.ERROR`

### Get Logs
```powershell
kaggle kernels logs username/kernel-slug
```

### Download Output
```powershell
kaggle kernels output username/kernel-slug -p "local/output/dir"
```

### List Output Files
```powershell
kaggle kernels files username/kernel-slug
```

### Delete Kernel
```powershell
kaggle kernels delete username/kernel-slug
```

## Dataset Operations

```powershell
# List own datasets
kaggle datasets list --mine --csv

# Download dataset
kaggle datasets download owner/dataset-slug -p "local/dir" --unzip

# Create/update dataset
kaggle datasets create -p "local/dir" --dir-mode zip
kaggle datasets version -p "local/dir" -m "Version notes"
```

## Monitor Loop Pattern

For long-running kernels (training jobs), poll in a loop:
```powershell
# Check every 2 minutes
while ($true) {
    $status = kaggle kernels status username/slug 2>&1
    Write-Host "$(Get-Date -Format 'HH:mm:ss') $status"
    if ($status -notmatch "RUNNING") { break }
    Start-Sleep -Seconds 120
}
# Then get logs
kaggle kernels logs username/slug
```

## Troubleshooting

- **"Authentication required"**: Check `~/.kaggle/kaggle.json` or `~/.kaggle/access_token`
- **"Dataset must be specified as owner/slug"**: Use `owner/dataset-name` format, not objects
- **Kernel status returns empty logs**: Kernel may still be building Docker image, wait 2-3 min
- **"Permission denied" for private kernels**: Use the full URL slug from push output, not the ID
- **Slug mismatch**: The push output shows the actual URL slug which may differ from the `id` field

## Project-Specific Notes

This project uses two notebook pairs:
- `02a_aggregation_comparison.ipynb` — T2V direction (methods 1-7)
- `02b_finetuning_eval.ipynb` — V2T direction (methods 8-12)

Required Kaggle datasets for NB2a:
- `shivramsaud/final-retrival` (master_dataset.csv)
- `shivramsaud/video-clip` (video clips)
- `shivramsaud/siglip2-embd` (NB1 outputs: .pt embeddings)

Required Kaggle datasets for NB2b:
- `shivramsaud/final-retrival` (master_dataset.csv)
- `blackpanter252/text-video-retrieval` (video clips — DIFFERENT path)
- `shivramsaud/siglip2-embd` (NB1 outputs: .pt embeddings)

Both notebooks need GPU (T4) and ~9hr session each.
