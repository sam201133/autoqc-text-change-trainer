---
description: Dataset Preparation Workflow
---

# Dataset Preparation

This workflow guides the process of preparing the DSText V2 dataset for the Text Change Detector model.

## Prerequisites

- Python 3.8+
- `opencv-python`, `numpy`, `tqdm`

## Steps

### 1. Download Dataset

> [!IMPORTANT]
> Because a direct download link requires authentication or specific access (VimTextSpotter), please manually download the DSText V2 dataset and place it at `datasets/DSTextV2`.
> Structure should be:
>
> ```
> datasets/DSTextV2/
>   ├── train/
>   │   ├── video_1/
>   │   └── ...
>   ├── test/
>   └── annotations/
>       ├── train.json
>       └── test.json
> ```

### 2. Run Preparation Script

Run the script to generate the Fixed ROI dataset.

```bash
python tools/dataset_prep.py --input_dir "datasets/DSTextV2" --output_dir "datasets/processed"
```

## Verify Output

Check `datasets/processed/train_samples.json` to ensure the format matches the spec:

```json
{
  "video_id": "...",
  "track_id": "...",
  "frame_id": 123,
  "roi_image": "...",
  "label": 1
}
```
