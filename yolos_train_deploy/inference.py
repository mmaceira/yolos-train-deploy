"""
Core inference module for object detection using YOLOS models.

This module provides reusable functions for loading models and running inference,
which can be used by both CLI scripts and API endpoints.
"""

import argparse
import json
import logging
import os
import sys

import torch
from PIL import Image, ImageDraw
from transformers import YolosConfig, YolosForObjectDetection, YolosImageProcessor

# Configure logging
logger = logging.getLogger(__name__)


def load_model(
    model_path: str, num_labels: int | None = None, use_pretrained: bool = False
) -> tuple[YolosForObjectDetection, YolosImageProcessor]:
    """
    Load a YOLOS model and image processor from a local path or pretrained model.

    Args:
        model_path: Path to the fine-tuned model directory or model name for pretrained.
                   If use_pretrained is True, this should be a model name like "hustvl/yolos-tiny".
        num_labels: Number of labels (including background). If None, will try to infer from config.
        use_pretrained: If True, load a pretrained model from HuggingFace. If False, load from local path.

    Returns:
        A tuple of (model, processor) where:
        - model: The loaded YOLOS model in eval mode
        - processor: The corresponding YolosImageProcessor

    Raises:
        FileNotFoundError: If the model path doesn't exist and use_pretrained is False.
    """
    if use_pretrained:
        model = YolosForObjectDetection.from_pretrained(model_path)
        processor = YolosImageProcessor.from_pretrained(model_path)
    else:
        config = YolosConfig.from_pretrained(model_path)
        if num_labels is not None:
            config.num_labels = num_labels
        model = YolosForObjectDetection.from_pretrained(
            model_path, config=config, ignore_mismatched_sizes=True
        )
        processor = YolosImageProcessor.from_pretrained(model_path)

    model.eval()
    return model, processor


def run_inference(
    image: Image.Image,
    model: YolosForObjectDetection,
    processor: YolosImageProcessor,
    threshold: float = 0.5,
) -> tuple[list[list[float]], list[int], list[float]]:
    """
    Run inference on a single PIL image.

    Args:
        image: PIL Image in RGB format.
        model: The YOLOS model (should be in eval mode).
        processor: The YolosImageProcessor for preprocessing and post-processing.
        threshold: Detection confidence threshold (default: 0.5).

    Returns:
        A tuple of (pred_boxes, pred_labels, pred_scores) where:
        - pred_boxes: List of bounding boxes, each as [xmin, ymin, xmax, ymax] in absolute coordinates
        - pred_labels: List of integer class labels
        - pred_scores: List of float confidence scores

    Example:
        >>> model, processor = load_model("saved_yolos-tiny", num_labels=2)
        >>> image = Image.open("test.jpg").convert("RGB")
        >>> boxes, labels, scores = run_inference(image, model, processor, threshold=0.5)
    """
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"]

    with torch.no_grad():
        outputs = model(pixel_values)

    # Post-process to get bounding boxes in absolute coordinates
    target_sizes = [image.size[::-1]]  # (height, width)
    results = processor.post_process_object_detection(
        outputs, threshold=threshold, target_sizes=target_sizes
    )

    result = results[0]
    pred_boxes = result["boxes"].tolist()  # [[xmin, ymin, xmax, ymax], ...]
    pred_labels = result["labels"].tolist()
    pred_scores = result["scores"].tolist()

    return pred_boxes, pred_labels, pred_scores


def load_ground_truth_from_pennfudan(
    root_dir: str, image_filename: str
) -> tuple[list[list[float]], list[int]]:
    """
    Loads ground-truth bounding boxes from PennFudanPed dataset masks.

    Args:
        root_dir: Root directory of PennFudanPed dataset (containing PNGImages/ and PedMasks/).
        image_filename: Name of the image file (e.g., "FudanPed00001.png").

    Returns:
        A tuple of (gt_boxes, gt_labels) where:
        - gt_boxes: List of bounding boxes in [xmin, ymin, xmax, ymax] format (absolute coordinates)
        - gt_labels: List of category IDs (all 1 for "person")
    """
    import os

    import numpy as np
    from PIL import Image

    # Find the corresponding mask file
    mask_name = image_filename.replace(".png", "_mask.png")
    mask_path = os.path.join(root_dir, "PedMasks", mask_name)

    if not os.path.exists(mask_path):
        logger.warning(f"Mask file not found: {mask_path}")
        return [], []

    # Load the image to get dimensions
    img_path = os.path.join(root_dir, "PNGImages", image_filename)
    if not os.path.exists(img_path):
        logger.warning(f"Image file not found: {img_path}")
        return [], []

    img = Image.open(img_path)
    w_img, h_img = img.size

    # Load mask and extract bounding boxes
    mask = Image.open(mask_path)
    mask_array = np.array(mask)
    obj_ids = np.unique(mask_array)
    obj_ids = obj_ids[obj_ids != 0]  # Remove background (0)

    gt_boxes = []
    gt_labels = []
    for obj_id in obj_ids:
        y_indices, x_indices = np.where(mask_array == obj_id)
        x_min, x_max = x_indices.min(), x_indices.max()
        y_min, y_max = y_indices.min(), y_indices.max()

        # Convert to [xmin, ymin, xmax, ymax] format
        gt_boxes.append([float(x_min), float(y_min), float(x_max), float(y_max)])
        gt_labels.append(1)  # "person" class label

    return gt_boxes, gt_labels


def load_ground_truth(
    annotation_file: str, image_filename: str
) -> tuple[list[list[float]], list[int]]:
    """
    Loads ground-truth bounding boxes and labels for a given image from an annotation JSON.
    The annotation JSON follows COCO format:
    {
      "images": [{"file_name": "abc.png", "height": ..., "width": ..., "id": 1}, ...],
      "annotations": [{"image_id": 1, "bbox": [xmin, ymin, xmax, ymax], "category_id": 3}, ...]
    }

    Args:
        annotation_file: Path to the annotation JSON file.
        image_filename: Name of the image file to look up.

    Returns:
        A tuple of (gt_boxes, gt_labels) where:
        - gt_boxes: List of bounding boxes in [xmin, ymin, xmax, ymax] format
        - gt_labels: List of category IDs
    """
    with open(annotation_file) as f:
        data = json.load(f)
    gt_boxes: list[list[float]] = []
    gt_labels: list[int] = []
    image_id = None
    for img in data["images"]:
        if img["file_name"] == image_filename:
            image_id = img["id"]
            break
    if image_id is None:
        logger.warning(f"Image {image_filename} not found in annotation file.")
        return gt_boxes, gt_labels

    for ann in data["annotations"]:
        if ann["image_id"] == image_id:
            gt_boxes.append(ann["bbox"])  # assumed [xmin, ymin, xmax, ymax]
            gt_labels.append(ann["category_id"])
    return gt_boxes, gt_labels


def draw_boxes_on_image(
    image: Image.Image,
    boxes: list[list[float]],
    labels: list[int],
    color: str = "red",
    label_text: str | None = None,
) -> Image.Image:
    """
    Draw bounding boxes on an image.
    Each box is drawn as a rectangle and annotated with its label.

    Args:
        image: PIL Image to draw on.
        boxes: List of bounding boxes in [xmin, ymin, xmax, ymax] format.
        labels: List of integer labels corresponding to boxes.
        color: Color for the bounding box outline and text.
        label_text: Optional text to display with the box (e.g., "GT" or "Pred").

    Returns:
        PIL Image with bounding boxes drawn.
    """
    draw = ImageDraw.Draw(image)
    try:
        from PIL import ImageFont

        font: ImageFont.FreeTypeFont | ImageFont.ImageFont = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12
        )
    except Exception:
        font = ImageFont.load_default()

    for box, label in zip(boxes, labels):
        # Convert box coordinates to integers
        box_coords = tuple(map(int, box))
        draw.rectangle(box_coords, outline=color, width=3)

        # Create label text
        text = f"ID: {label}"
        if label_text:
            text = f"{label_text}: {label}"

        # Get text size for background
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        # Draw background for text
        text_bg: list[float] = [
            float(box_coords[0]),
            float(box_coords[1]) - text_height - 2,
            float(box_coords[0]) + text_width + 4,
            float(box_coords[1]),
        ]
        draw.rectangle(text_bg, fill=color)

        # Draw text
        draw.text(
            (box_coords[0] + 2, box_coords[1] - text_height - 2), text, fill="white", font=font
        )
    return image


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments for inference CLI.

    Returns:
        argparse.Namespace: Parsed arguments with validated paths.
    """
    parser = argparse.ArgumentParser(
        description="Run inference on images from an input folder using YOLOS-tiny.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input_folder",
        type=str,
        required=True,
        help="Path to the folder containing input images (processes first 5 images).",
    )
    parser.add_argument(
        "--annotation_file",
        type=str,
        default=None,
        help="Path to the annotation JSON file in COCO format (optional).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="saved_yolos-tiny",
        help="Path to the fine-tuned model directory or model name for the pretrained model.",
    )
    parser.add_argument(
        "--use_pretrained",
        action="store_true",
        help="Flag to use the pretrained YOLOS-tiny model instead of the fine-tuned version.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Detection confidence threshold for inference (0.0 to 1.0).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Directory where the resulting images will be saved.",
    )
    parser.add_argument(
        "--num_labels",
        type=int,
        default=2,
        help="Number of labels (including background) for fine-tuned models.",
    )
    parser.add_argument(
        "--show_ground_truth",
        action="store_true",
        help="Show ground truth annotations from PennFudanPed dataset (requires dataset root directory).",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=None,
        help="Root directory of PennFudanPed dataset (for --show_ground_truth). Defaults to parent of input_folder.",
    )
    args = parser.parse_args()

    # Validate paths
    if not os.path.isdir(args.input_folder):
        logger.error(f"Input folder does not exist: {args.input_folder}")
        sys.exit(1)

    if args.annotation_file and not os.path.isfile(args.annotation_file):
        logger.error(f"Annotation file does not exist: {args.annotation_file}")
        sys.exit(1)

    if not args.use_pretrained and not os.path.isdir(args.model_path):
        logger.error(f"Model path does not exist: {args.model_path}")
        sys.exit(1)

    if not (0.0 <= args.threshold <= 1.0):
        logger.error(f"Threshold must be between 0.0 and 1.0, got {args.threshold}")
        sys.exit(1)

    return args


def main() -> None:
    """
    Main entry point for CLI inference.

    This function can be used as a console script entry point.
    """
    # Configure logging for CLI
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    args = parse_args()

    try:
        # Load model and image processor
        logger.info(f"Loading model from: {args.model_path}")
        model, image_processor = load_model(
            args.model_path,
            num_labels=args.num_labels if not args.use_pretrained else None,
            use_pretrained=args.use_pretrained,
        )
        logger.info("Model loaded successfully")

        os.makedirs(args.output_dir, exist_ok=True)

        # Get list of image files from the input folder
        allowed_extensions = (".jpg", ".jpeg", ".png")
        image_files = [
            f
            for f in os.listdir(args.input_folder)
            if f.lower().endswith(allowed_extensions)
            and os.path.isfile(os.path.join(args.input_folder, f))
        ]
        image_files.sort()  # sort alphabetically

        if len(image_files) < 5:
            logger.warning(
                f"Not enough images in the folder. Expected at least 5 images, found {len(image_files)}."
            )
            logger.info(f"Processing {len(image_files)} images instead")
            selected_images = image_files
        else:
            # Select the first 5 images
            selected_images = image_files[:5]

        logger.info(f"Processing {len(selected_images)} images")

        for image_file in selected_images:
            image_path = os.path.join(args.input_folder, image_file)
            try:
                image = Image.open(image_path).convert("RGB")
            except Exception as e:
                logger.error(f"Error opening image {image_path}: {e}")
                continue

            # Run inference to get predicted bounding boxes, labels, and scores
            pred_boxes, pred_labels, pred_scores = run_inference(
                image, model, image_processor, threshold=args.threshold
            )
            logger.info(
                f"Image '{image_file}': Detected {len(pred_boxes)} objects with scores: {pred_scores}"
            )

            # Create a copy for drawing predictions
            image_with_preds = image.copy()

            # Draw predictions in red
            if pred_boxes:
                image_with_preds = draw_boxes_on_image(
                    image_with_preds, pred_boxes, pred_labels, color="red", label_text="Pred"
                )

            # Draw ground-truth boxes if requested
            gt_boxes: list[list[float]] = []
            gt_labels: list[int] = []
            if args.show_ground_truth:
                # Determine dataset root
                if args.dataset_root:
                    dataset_root = args.dataset_root
                else:
                    # Try to infer from input_folder (assume it's PNGImages subdirectory)
                    input_parent = os.path.dirname(args.input_folder)
                    if os.path.basename(input_parent) == "PennFudanPed" or os.path.exists(
                        os.path.join(input_parent, "PedMasks")
                    ):
                        dataset_root = input_parent
                    else:
                        # Try parent of parent
                        dataset_root = os.path.dirname(input_parent)
                        if not os.path.exists(os.path.join(dataset_root, "PedMasks")):
                            logger.warning(
                                "Could not find PedMasks directory. Skipping ground truth."
                            )
                            dataset_root = None

                if dataset_root:
                    gt_boxes, gt_labels = load_ground_truth_from_pennfudan(dataset_root, image_file)
                    if gt_boxes:
                        image_with_preds = draw_boxes_on_image(
                            image_with_preds, gt_boxes, gt_labels, color="green", label_text="GT"
                        )
                        logger.info(
                            f"Image '{image_file}': Found {len(gt_boxes)} ground-truth boxes"
                        )
                    else:
                        logger.warning(f"No ground-truth annotations found for image {image_file}.")

            # Also check for annotation file (COCO format)
            elif args.annotation_file:
                gt_boxes, gt_labels = load_ground_truth(args.annotation_file, image_file)
                if gt_boxes:
                    image_with_preds = draw_boxes_on_image(
                        image_with_preds, gt_boxes, gt_labels, color="green", label_text="GT"
                    )
                    logger.info(f"Image '{image_file}': Found {len(gt_boxes)} ground-truth boxes")
                else:
                    logger.warning(f"No ground-truth annotations found for image {image_file}.")

            # Save the resulting image
            output_filename = f"inference_result_{image_file}"
            output_path = os.path.join(args.output_dir, output_filename)
            image_with_preds.save(output_path)
            logger.info(f"Inference result saved to {output_path}")

    except Exception as e:
        logger.error(f"Error during inference: {e}", exc_info=True)
        sys.exit(1)
