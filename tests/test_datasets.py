"""
Smoke tests for dataset classes.

Tests that datasets can be instantiated and return samples without errors.
"""

import os
import tempfile

import numpy as np
import torch
from PIL import Image

from yolos_train_deploy.datasets import PennFudanDataset, get_transforms


def create_dummy_image(path: str, size: tuple[int, int] = (640, 480)) -> None:
    """Create a dummy RGB image file."""
    img = Image.new("RGB", size, color=(128, 128, 128))
    img.save(path)


def create_dummy_mask(path: str, size: tuple[int, int] = (640, 480), num_objects: int = 2) -> None:
    """Create a dummy mask image with object regions."""
    mask = Image.new("L", size, color=0)
    pixels = np.array(mask)

    # Add some object regions
    h, w = size[1], size[0]
    for i in range(1, num_objects + 1):
        # Create a rectangular region for each object
        x1, y1 = 50 * i, 50 * i
        x2, y2 = min(150 * i, w), min(150 * i, h)
        pixels[y1:y2, x1:x2] = i

    mask = Image.fromarray(pixels)
    mask.save(path)


def test_pennfudan_dataset_smoke() -> None:
    """Test that PennFudanDataset can be instantiated and returns a sample."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create directory structure
        png_dir = os.path.join(tmpdir, "PNGImages")
        mask_dir = os.path.join(tmpdir, "PedMasks")
        os.makedirs(png_dir)
        os.makedirs(mask_dir)

        # Create dummy images and masks
        for i in range(3):
            img_path = os.path.join(png_dir, f"FudanPed{i + 1:05d}.png")
            mask_path = os.path.join(mask_dir, f"FudanPed{i + 1:05d}_mask.png")
            create_dummy_image(img_path)
            create_dummy_mask(mask_path)

        # Test dataset instantiation and sample retrieval
        transform = get_transforms(is_training=False)
        dataset = PennFudanDataset(root=tmpdir, transform=transform)

        assert len(dataset) == 3, "Dataset should have 3 samples"

        # Get a sample
        image, target = dataset[0]

        # Check that image is a tensor
        assert isinstance(image, torch.Tensor), "Image should be a torch.Tensor"
        assert image.dim() == 3, "Image should have shape (C, H, W)"
        assert image.shape[0] == 3, "Image should have 3 channels (RGB)"

        # Check that target has expected keys
        assert "boxes" in target, "Target should have 'boxes' key"
        assert "class_labels" in target, "Target should have 'class_labels' key"
        assert "orig_size" in target, "Target should have 'orig_size' key"

        # Check boxes shape
        assert isinstance(target["boxes"], torch.Tensor), "Boxes should be a torch.Tensor"
        assert target["boxes"].dim() == 2, "Boxes should have shape (N, 4)"
        assert target["boxes"].shape[1] == 4, "Each box should have 4 coordinates"

        # Check labels
        assert isinstance(target["class_labels"], torch.Tensor), "Labels should be a torch.Tensor"
        assert (
            len(target["class_labels"]) == target["boxes"].shape[0]
        ), "Number of labels should match number of boxes"
