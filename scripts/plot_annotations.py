#!/usr/bin/env python
"""
Example script for plotting annotations from PennFudanPed dataset.

This script demonstrates how to use the visualization utilities
to plot annotations from the PennFudanPed dataset.
"""

import argparse
from pathlib import Path

import torch
from PIL import Image

from yolos_train_deploy.datasets import PennFudanDataset
from yolos_train_deploy.visualization import (
    draw_normalized_boxes_on_pil_image,
)


def plot_pennfudan_dataset_sample(root_dir: Path, output_path: Path) -> None:
    """
    Plot annotations from PennFudanPed dataset using the dataset class.

    Args:
        root_dir: Root directory containing PNGImages/ and PedMasks/
        output_path: Path to save the annotated image
    """
    # Initialize dataset WITHOUT transforms
    dataset = PennFudanDataset(root=str(root_dir), transform=None)

    # Get the first sample from the dataset
    img_tensor, target = dataset[0]

    # Convert tensor back to PIL Image if needed
    if isinstance(img_tensor, torch.Tensor):
        # Convert from (C, H, W) tensor with values in [0, 1] back to PIL Image
        img_tensor = img_tensor * 255.0  # Scale back to [0, 255]
        img_tensor = img_tensor.byte()  # Convert to uint8
        img_tensor = img_tensor.permute(1, 2, 0)  # Convert from (C, H, W) to (H, W, C)
        img = Image.fromarray(img_tensor.cpu().numpy(), mode="RGB")
    else:
        img = img_tensor

    # Extract normalized bounding boxes and class labels from target
    boxes = target["boxes"]
    labels = target["class_labels"]

    # Draw bounding boxes and labels on the image (green for ground truth)
    draw_normalized_boxes_on_pil_image(img, boxes, labels, color="green", width=3)

    # Save the annotated image
    img.save(output_path)
    print(f"Annotated image saved to: {output_path}")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Plot annotations from PennFudanPed dataset")
    parser.add_argument(
        "--root_dir",
        type=str,
        default="data/PennFudanPed",
        help="Root directory containing PNGImages/ and PedMasks/",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="demo_annotated.jpg",
        help="Output path for the annotated image",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    root_dir = Path(args.root_dir)
    output_path = Path(args.output)

    plot_pennfudan_dataset_sample(root_dir, output_path)
