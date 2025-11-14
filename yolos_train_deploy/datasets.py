"""
Dataset classes for object detection training.

This module provides PyTorch Dataset implementations for:
- PennFudanDataset: Penn-Fudan Pedestrian Detection dataset (mask-based)

The dataset converts annotations to YOLO format (normalized center coordinates)
and supports Albumentations transforms for data augmentation.
"""

import glob
import os
from typing import Any

import albumentations as A  # noqa: N812
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset


def get_transforms(is_training: bool = True) -> A.Compose:
    """
    Create an Albumentations Compose object for image and bounding box transformations.

    The transforms work with YOLO-format bounding boxes:
    - Format: "yolo" means boxes are (cx, cy, width, height), all normalized [0, 1]
    - label_fields=["class_labels"] keeps class labels synchronized with each box

    Args:
        is_training: If True, applies data augmentation (horizontal flip, rotation, color jitter).
                     If False, only applies ToTensorV2 conversion.

    Returns:
        An Albumentations Compose object configured for YOLO-format bounding boxes.

    Example:
        >>> train_transform = get_transforms(is_training=True)
        >>> val_transform = get_transforms(is_training=False)
    """
    if is_training:
        return A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.02,
                    scale_limit=0.2,
                    rotate_limit=10,
                    p=0.5,
                ),
                A.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    p=0.5,
                ),
                ToTensorV2(),  # Convert np array -> torch.Tensor
            ],
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
                min_area=0,
                min_visibility=0.0,
            ),
        )
    else:
        return A.Compose(
            [
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(
                format="yolo",
                label_fields=["class_labels"],
                min_area=0,
                min_visibility=0.0,
            ),
        )


class PennFudanDataset(Dataset):  # type: ignore[misc]
    """
    Dataset for Penn-Fudan Pedestrian Detection.

    This dataset reads images and segmentation masks from the PennFudanPed dataset.
    Each image typically contains multiple pedestrian instances. The masks are converted
    into bounding boxes, and all pedestrians are treated as a single class (label 1).

    Dataset Format:
        - Images: PNG files in `PNGImages/` subdirectory
        - Masks: PNG files in `PedMasks/` subdirectory (segmentation masks)
        - Each mask pixel value corresponds to an object instance ID
        - Background pixels have value 0

    Output Format:
        - Returns (image_tensor, target_dict) where:
          - image_tensor: torch.Tensor of shape (C, H, W), normalized to [0, 1]
          - target_dict: Dictionary with keys:
            - "boxes": torch.Tensor of shape (N, 4) in YOLO format [cx, cy, w, h] (normalized)
            - "class_labels": torch.Tensor of shape (N,) with integer class IDs (all 1 for "person")
            - "orig_size": Tuple (height, width) of original image dimensions
    """

    def __init__(self, root: str, transform: A.Compose | None = None):
        """
        Initialize the PennFudanDataset.

        Args:
            root: Root directory of the PennFudanPed dataset. Should contain:
                 - PNGImages/ subdirectory with PNG image files
                 - PedMasks/ subdirectory with PNG mask files
            transform: Optional Albumentations Compose object for data augmentation.
                      Should support bounding box transforms with format="yolo".

        Raises:
            AssertionError: If the number of images and masks don't match.
        """
        self.root = root
        self.transform = transform

        # Find all images and masks
        self.imgs = sorted(glob.glob(os.path.join(root, "PNGImages", "*.png")))
        self.masks = sorted(glob.glob(os.path.join(root, "PedMasks", "*.png")))

        assert len(self.imgs) == len(self.masks), (
            f"Number of images ({len(self.imgs)}) and masks ({len(self.masks)}) "
            "should match in Penn-Fudan dataset!"
        )

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.imgs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, Any]]:
        """
        Get a single sample from the dataset.

        Args:
            idx: Index of the sample to retrieve.

        Returns:
            A tuple of (image_tensor, target_dict) where:
            - image_tensor: torch.Tensor of shape (C, H, W), float32, values in [0, 1]
            - target_dict: Dictionary containing:
              - "boxes": torch.Tensor of shape (N, 4) in YOLO format [cx, cy, w, h] (normalized)
              - "class_labels": torch.Tensor of shape (N,) with integer class IDs
              - "orig_size": Tuple (height, width) of original image dimensions
        """
        # 1) Load the image and mask
        img_path = self.imgs[idx]
        mask_path = self.masks[idx]

        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        # 2) Extract bounding boxes from segmentation masks in YOLO format (cx, cy, w, h)
        mask_array = np.array(mask)
        obj_ids = np.unique(mask_array)
        obj_ids = obj_ids[obj_ids != 0]  # Remove background (0)

        boxes: list[tuple[float, float, float, float]] = []
        labels: list[int] = []

        w_img, h_img = img.size  # (width, height)

        for obj_id in obj_ids:
            y_indices, x_indices = np.where(mask_array == obj_id)
            x_min, x_max = x_indices.min(), x_indices.max()
            y_min, y_max = y_indices.min(), y_indices.max()

            width = x_max - x_min
            height = y_max - y_min
            x_center = x_min + width / 2.0
            y_center = y_min + height / 2.0

            # Normalize to [0, 1]
            x_center /= w_img
            y_center /= h_img
            width /= w_img
            height /= h_img

            boxes.append((x_center, y_center, width, height))
            labels.append(1)  # "person" class label

        # 3) Apply Albumentations transform
        image: np.ndarray | torch.Tensor = np.array(img)  # shape (H, W, 3)

        if self.transform is not None:
            transformed = self.transform(
                image=image,
                bboxes=boxes,
                class_labels=labels,
            )
            image = transformed["image"]
            boxes = list(transformed["bboxes"])
            labels = list(transformed["class_labels"])

        # 4) Convert to Tensors
        if len(boxes) > 0:
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)

        labels_tensor = torch.as_tensor(labels, dtype=torch.int64)

        if isinstance(image, np.ndarray):
            # Albumentations did not convert to tensor -> do it here
            img_tensor = torch.from_numpy(image).permute(2, 0, 1)  # (C, H, W)
            image_tensor = img_tensor.float() / 255.0
        else:
            # Already a tensor (e.g. from ToTensorV2)
            image_tensor = image

        target: dict[str, Any] = {
            "boxes": boxes_tensor,
            "class_labels": labels_tensor,
            "orig_size": (img.height, img.width),
        }

        return image_tensor, target
