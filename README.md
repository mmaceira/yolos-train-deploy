# YOLOS Training & Deployment Example

A simple, end-to-end example demonstrating how to train and deploy YOLOS-tiny object detection models. This repository provides a clear, practical workflow for fine-tuning YOLOS models on custom datasets (PennFudanPed) and deploying them via a Dockerized Flask API.

**What This Example Covers:**
- 🚂 **Training**: Simple training pipeline with YOLOS-tiny, including data loading, model fine-tuning, and checkpointing
- 🔍 **Inference**: Run predictions via CLI or programmatic API, with support for both pretrained and fine-tuned models
- 📊 **Visualization**: Visualize predictions and compare with ground truth annotations
- 🐳 **Deployment**: Deploy trained models as a Dockerized Flask API with REST endpoints
- 📚 **Learning**: Clean, well-documented code structure perfect for understanding the training-to-deployment workflow

## Quick Start

1. **Install**: See [Installation Guide](docs/INSTALLATION.md)
2. **Get Dataset**: See [Dataset Guide](docs/DATASET.md)
3. **Train**: See [Training Guide](docs/TRAINING.md)
4. **Inference**: See [Inference Guide](docs/INFERENCE.md)
5. **Docker API**: See [Docker README](docker/README.md)

## Project Structure

```
yolos-train-deploy/
├── yolos_train_deploy/                # Main package
│   ├── datasets.py                    # Dataset classes
│   ├── training.py                   # Training logic
│   ├── inference.py                  # Inference functions
│   └── visualization.py              # Visualization utilities
├── scripts/                          # CLI entry points
│   ├── train_yolos.py               # Training script
│   ├── run_inference.py             # Inference script
│   └── plot_annotations.py          # Example visualization script
├── docker/                           # Dockerized Flask API
│   ├── app.py                       # Flask application with /predict endpoint
│   ├── Dockerfile                   # Container build instructions
│   ├── pyproject.toml             # Python dependencies for the API
│   └── README.md                    # Detailed Docker usage instructions
├── tests/                            # Test suite
│   ├── test_datasets.py             # Dataset smoke tests
│   └── test_inference.py            # Inference smoke tests
├── docs/                             # Documentation
│   ├── INSTALLATION.md              # Installation and dependencies
│   ├── DATASET.md                   # Dataset download and structure
│   ├── TRAINING.md                  # Training usage and parameters
│   ├── INFERENCE.md                 # Inference usage (CLI and programmatic)
│   ├── TESTING.md                   # Testing instructions
│   └── DEVELOPMENT.md               # Development guide (linting, formatting, commits)
├── pyproject.toml                   # Package configuration and metadata
└── README.md                        # This file
```

### Package Modules

- **`yolos_train_deploy.datasets`**: Dataset class for PennFudanPed (mask-based format)
- **`yolos_train_deploy.training`**: Core training functions including model setup, training loop, evaluation, and checkpointing
- **`yolos_train_deploy.inference`**: Model loading and inference functions for both CLI and API use
- **`yolos_train_deploy.visualization`**: Utilities for drawing bounding boxes and visualizing annotations

## Documentation

- 📦 [Installation Guide](docs/INSTALLATION.md) - Setup and dependencies
- 📊 [Dataset Guide](docs/DATASET.md) - Download and structure
- 🚂 [Training Guide](docs/TRAINING.md) - Training usage and parameters
- 🔍 [Inference Guide](docs/INFERENCE.md) - CLI and programmatic usage
- 🧪 [Testing Guide](docs/TESTING.md) - Running tests
- 🛠️ [Development Guide](docs/DEVELOPMENT.md) - Code quality, linting, commits
- 🐳 [Docker API](docker/README.md) - Dockerized Flask API

## License & References

This project uses:

- **YOLOS** (You Only Look at One Sequence) from Hugging Face Transformers
  - Model: [hustvl/yolos-tiny](https://huggingface.co/hustvl/yolos-tiny)
  - Paper: [You Only Look at One Sequence: Rethinking Transformer in Vision through Object Detection](https://arxiv.org/abs/2106.00666)

- **PennFudanPed Dataset**
  - [Penn-Fudan Database for Pedestrian Detection and Segmentation](https://www.cis.upenn.edu/~jshi/ped_html/)

- **Hugging Face Transformers**
  - [Transformers Library](https://github.com/huggingface/transformers)

If you use this code or models, please cite the respective papers and acknowledge the original authors.
