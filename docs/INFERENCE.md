# Inference Guide

## CLI Inference

Run inference on a folder of images:

```bash
python scripts/run_inference.py \
  --input_folder ./data/PennFudanPed/PNGImages \
  --model_path ./output_yolos_tiny \
  --output_dir ./inference_results \
  --threshold 0.5 \
  --show_ground_truth
```

This will show predictions in **red** and ground truth annotations in **green**.

## Parameters

- `--input_folder`: Path to folder containing input images (processes first 5 images)
- `--model_path`: Path to trained model directory or pretrained model name
- `--output_dir`: Directory to save inference results with visualizations
- `--threshold`: Detection confidence threshold (default: 0.4)
- `--show_ground_truth`: Show ground truth annotations from PennFudanPed dataset (green boxes with "GT" label)
- `--dataset_root`: Root directory of PennFudanPed dataset (for --show_ground_truth). Auto-detected if input_folder is inside dataset
- `--annotation_file`: (Optional) Path to annotation JSON in COCO format for ground-truth comparison
- `--use_pretrained`: Use pretrained YOLOS-tiny model instead of fine-tuned version
- `--num_labels`: Number of labels for fine-tuned models (default: 2)

**Note:** When using `--show_ground_truth`, predictions are shown in **red** with "Pred" labels, and ground truth annotations are shown in **green** with "GT" labels.

## Programmatic Usage

```python
from yolos_train_deploy.inference import load_model, run_inference
from PIL import Image

# Load model
model, processor = load_model("saved_yolos-tiny", num_labels=2)

# Run inference
image = Image.open("sample.jpg").convert("RGB")
boxes, labels, scores = run_inference(image, model, processor, threshold=0.5)

print(f"Detected {len(boxes)} objects")
```

## Dockerized API

For Docker API usage, see [Docker README](../docker/README.md).

**Quick start:**

```bash
# Build from project root
docker build -f docker/Dockerfile -t yolos-api .
docker run -p 5000:5000 yolos-api
# Note: The model from output_yolos_tiny/ is copied as saved_yolos-tiny in the container
# MODEL_PATH defaults to "saved_yolos-tiny" (no need to set it)
# NUM_LABELS defaults to 2 (no need to set it unless you have a different number)
```

**Example request using curl:**

```bash
curl -X POST "http://localhost:5000/predict?threshold=0.5" \
  -F "image=@data/PennFudanPed/PNGImages/FudanPed00001.png"
```

**Example JSON response:**

```json
{
  "num_objects": 2,
  "boxes": [
    [86.1234, 90.5467, 220.1123, 270.8799],
    [300.1234, 125.5467, 400.1123, 320.8799]
  ],
  "labels": [0, 1],
  "scores": [0.95, 0.78]
}
```

The API expects the image file in the `image` field of form-data. Bounding boxes are returned in `[xmin, ymin, xmax, ymax]` format. An optional `threshold` query parameter can be used to adjust the detection confidence threshold.

