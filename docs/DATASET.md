# Dataset Guide

## PennFudanPed Dataset

The PennFudanPed dataset can be downloaded from:
- Official source: [Penn-Fudan Database](https://www.cis.upenn.edu/~jshi/ped_html/)
- Or search for "PennFudanPed dataset" for alternative download links

## Expected Folder Structure

```
data/PennFudanPed/
├── PNGImages/
│   ├── FudanPed00001.png
│   ├── FudanPed00002.png
│   └── ...
└── PedMasks/
    ├── FudanPed00001_mask.png
    ├── FudanPed00002_mask.png
    └── ...
```

## Visualization

Plot ground truth annotations from the dataset:

```bash
python scripts/plot_annotations.py --root_dir ./data/PennFudanPed --output demo_annotated.jpg
```

This script visualizes the ground truth annotations (green boxes) extracted from the dataset masks, useful for verifying that the dataset is loaded correctly before training.

