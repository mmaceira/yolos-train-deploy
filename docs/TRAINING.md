# Training Guide

## Basic Training

Train the YOLOS-tiny model using the training script:

```bash
python scripts/train_yolos.py \
  --root_dir ./data/PennFudanPed \
  --epochs 20 \
  --batch_size 4 \
  --save_dir ./output_yolos_tiny
```

## Parameters

**Key parameters:**
- `--root_dir`: Path to dataset root directory
- `--epochs`: Number of training epochs (default: 5)
- `--batch_size`: Training batch size (default: 2)
- `--save_dir`: Directory to save the trained model (default: `./saved_yolos-tiny`)
- `--lr`: Learning rate for non-backbone parameters (default: 1e-4)
- `--lr_backbone`: Learning rate for backbone parameters (default: 1e-5)
- `--patience`: Early stopping patience (default: 3)
- `--confidence_threshold`: Detection threshold (default: 0.5)
- `--use_mixed_precision`: Enable mixed precision training (FP16)
- `--save_inference_samples`: Save inference samples during validation

## Programmatic Usage

You can also use the training module programmatically:

```python
from yolos_train_deploy.training import main, setup_logging
import argparse

args = argparse.Namespace(
    root_dir="./data/PennFudanPed",
    epochs=20,
    batch_size=4,
    # ... other parameters
)

main(args)
```

