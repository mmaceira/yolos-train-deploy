"""
Visualization utilities for object detection annotations and predictions.

This module provides functions for drawing bounding boxes on images
and visualizing dataset annotations.
"""

from collections.abc import Sequence
from typing import Any

from PIL import Image, ImageDraw


def draw_normalized_boxes_on_pil_image(
    img: Image.Image,
    boxes_norm: Sequence[Any],
    labels: Sequence[Any] | None = None,
    color: str = "red",
    width: int = 2,
) -> None:
    """
    Draw bounding boxes (in place) on a PIL image, where each box is
    in [x_center, y_center, width, height] normalized coordinates.

    Args:
        img: The image to draw on.
        boxes_norm: Sequence of boxes, each in [cx, cy, w, h] format (values in [0, 1]).
        labels: Sequence of class labels for each box (optional).
        color: Outline color for boxes.
        width: Outline thickness.
    """
    draw = ImageDraw.Draw(img)
    img_w, img_h = img.size

    for i, box in enumerate(boxes_norm):
        # Convert to list if the box is a tensor-like object
        if hasattr(box, "tolist"):
            box = box.tolist()
        cx, cy, w, h = box

        # Convert from center-based normalized coordinates to pixel corners
        xmin = (cx - w / 2) * img_w
        ymin = (cy - h / 2) * img_h
        xmax = (cx + w / 2) * img_w
        ymax = (cy + h / 2) * img_h

        # Draw the bounding box
        draw.rectangle([xmin, ymin, xmax, ymax], outline=color, width=width)

        # Optionally, draw the label text if provided
        if labels is not None:
            label = labels[i]
            label_str = str(label.item() if hasattr(label, "item") else label)
            draw.text((xmin, ymin), label_str, fill=color)
