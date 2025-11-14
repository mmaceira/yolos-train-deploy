"""
Training module for YOLOS object detection models.

This module provides reusable functions for training YOLOS models,
which can be used by both CLI scripts and programmatic interfaces.
"""

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from transformers import (
    YolosConfig,
    YolosForObjectDetection,
    YolosImageProcessor,
    get_cosine_schedule_with_warmup,
)

from yolos_train_deploy.datasets import (
    PennFudanDataset,
    get_transforms,
)


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """
    Configure logging for the application.

    Returns:
        A configured logger instance.
    """
    logger = logging.getLogger("yolos_training")
    logger.setLevel(level)
    if not logger.handlers:
        console = logging.StreamHandler()
        console.setLevel(level)
        formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s")
        console.setFormatter(formatter)
        logger.addHandler(console)
    return logger


def collate_fn(batch: list[tuple[Any, Any]]) -> tuple[list[Any], list[Any]]:
    """
    Custom collate function to combine samples into a batch.

    Args:
        batch: List of tuples where each tuple is (image, target).

    Returns:
        A tuple of lists: (images, targets).
    """
    images, targets = list(zip(*batch))
    return list(images), list(targets)


def draw_boxes(image: Image.Image, boxes: list[Any], color: str = "red", width: int = 3) -> None:
    """
    Draw bounding boxes on a PIL image.

    Args:
        image: The PIL image on which to draw.
        boxes: A list of boxes (each in [xmin, ymin, xmax, ymax] format).
        color: The color for the bounding box outline.
        width: The width of the bounding box outline.
    """
    draw = ImageDraw.Draw(image)
    for box in boxes:
        if isinstance(box, torch.Tensor):
            box = box.tolist()
        draw.rectangle(box, outline=color, width=width)


def get_data_loaders(
    root_dir: str, batch_size: int, logger: logging.Logger
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    """
    Prepare training and validation DataLoaders with an 80/20 split.
    Uses Albumentations transforms instead of torchvision transforms.
    """
    logger.info(f"Using PennFudanPed dataset from {root_dir}")
    train_transform = get_transforms(is_training=True)
    val_transform = get_transforms(is_training=False)

    dataset_full = PennFudanDataset(
        root=root_dir,
        transform=None,  # We'll apply transforms AFTER splitting, see below
    )

    # Split into train and validation
    n_total = len(dataset_full)
    n_val = int(0.2 * n_total)
    n_train = n_total - n_val
    train_dataset, val_dataset = random_split(dataset_full, [n_train, n_val])

    # Now, wrap each subset with its own transform.
    # Subset.dataset is the underlying dataset which has transform attribute
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform

    logger.info(f"Dataset split: {n_train} training samples, {n_val} validation samples")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=1,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=1,
        pin_memory=True,
    )

    return train_loader, val_loader


def get_model_and_processor(
    model_name: str = "hustvl/yolos-tiny", num_labels: int = 2
) -> tuple[YolosForObjectDetection, YolosImageProcessor]:
    """
    Loads the YOLOS model and image processor.

    Args:
        model_name: Pre-trained model name.
        num_labels: Number of labels (including background).

    Returns:
        model: The YOLOS model.
        image_processor: The corresponding image processor.
    """
    config = YolosConfig.from_pretrained(model_name)
    config.num_labels = num_labels
    model = YolosForObjectDetection.from_pretrained(
        model_name, config=config, ignore_mismatched_sizes=True
    )
    image_processor = YolosImageProcessor.from_pretrained(model_name)
    return model, image_processor


def train_model(
    model: torch.nn.Module,
    image_processor: YolosImageProcessor,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler | None,
    device: torch.device,
    epochs: int,
    logger: logging.Logger,
    args: argparse.Namespace,
) -> torch.nn.Module:
    """
    Train the YOLOS model with early stopping and checkpointing.

    Args:
        model: The YOLOS object detection model.
        image_processor: The image processor for resizing/normalization.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        optimizer: Optimizer for model parameters.
        scheduler: Learning rate scheduler.
        device: Device on which to run the training.
        epochs: Number of training epochs.
        logger: Logger for logging training progress.
        args: Command line arguments.

    Returns:
        The best model based on validation performance.
    """
    model.train()
    best_val_loss = float("inf")
    best_model: dict[str, Any] | None = None
    patience_counter = 0
    scaler: GradScaler | None = GradScaler() if args.use_mixed_precision else None

    # Create checkpoint directory
    checkpoint_dir = Path(args.save_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        epoch_start_time = time.time()
        total_loss = 0.0
        model.train()

        for i, (images, targets) in enumerate(train_loader):
            # Convert PIL images to tensors if needed
            if isinstance(images[0], Image.Image):
                images_tensor = [transforms.ToTensor()(img) for img in images]
                images_gpu = [img.to(device) for img in images_tensor]
            else:
                images_gpu = [img.to(device) for img in images]

            # Let the image processor handle all preprocessing including normalization
            encoding = image_processor(images_gpu, return_tensors="pt")
            pixel_values = encoding["pixel_values"].to(device)

            # Prepare labels for the model
            detr_targets = []
            for t in targets:
                detr_targets.append(
                    {"boxes": t["boxes"].to(device), "class_labels": t["class_labels"].to(device)}
                )

            # Mixed precision training
            if args.use_mixed_precision and scaler is not None:
                with autocast():
                    outputs = model(pixel_values=pixel_values, labels=detr_targets)
                    loss = outputs.loss

                optimizer.zero_grad()
                scaler.scale(loss).backward()

                # Gradient clipping
                if args.gradient_clip_val > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip_val)

                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(pixel_values=pixel_values, labels=detr_targets)
                loss = outputs.loss

                optimizer.zero_grad()
                loss.backward()

                # Gradient clipping
                if args.gradient_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip_val)

                optimizer.step()

            # Update learning rate
            if scheduler is not None:
                scheduler.step()

            total_loss += loss.item()

            # Log more frequently
            if (i + 1) % 2 == 0:
                logger.info(
                    f"Epoch {epoch + 1}, Step {i + 1}/{len(train_loader)}: loss={loss.item():.4f}, lr={optimizer.param_groups[0]['lr']:.6f}"
                )

        avg_train_loss = total_loss / len(train_loader)

        # Evaluate on validation set
        val_loss = evaluate_model(
            model,
            image_processor,
            val_loader,
            device,
            args.save_inference_samples,
            logger,
            confidence_threshold=args.confidence_threshold,
            return_loss=True,
            save_dir=Path(args.save_dir),
        )

        epoch_time = time.time() - epoch_start_time
        logger.info(
            f"Epoch {epoch + 1}/{epochs} -> Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}, Time: {epoch_time:.2f}s"
        )

        # Save checkpoint
        if (epoch + 1) % args.checkpoint_frequency == 0:
            checkpoint_path = checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pt"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": avg_train_loss,
                    "val_loss": val_loss,
                },
                checkpoint_path,
            )
            logger.info(f"Saved checkpoint to {checkpoint_path}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = model.state_dict().copy()
            patience_counter = 0

            # Save best model
            best_model_path = Path(args.save_dir) / "best_model.pt"
            torch.save(model.state_dict(), best_model_path)
            logger.info(f"New best model saved with validation loss: {val_loss:.4f}")
        else:
            patience_counter += 1
            logger.info(f"Early stopping patience: {patience_counter}/{args.patience}")

            if patience_counter >= args.patience:
                logger.info(f"Early stopping triggered after {epoch + 1} epochs")
                break

    # Load best model
    if best_model is not None:
        model.load_state_dict(best_model)
        logger.info("Loaded best model based on validation performance")

    return model


def evaluate_model(
    model: torch.nn.Module,
    image_processor: YolosImageProcessor,
    val_loader: DataLoader[Any],
    device: torch.device,
    save_inference_samples: bool,
    logger: logging.Logger,
    confidence_threshold: float = 0.5,
    return_loss: bool = False,
    save_dir: Path | None = None,
) -> float:
    """
    Run evaluation on the validation set and optionally save inference samples.

    Args:
        model: The YOLOS object detection model.
        image_processor: The image processor for post-processing.
        val_loader: DataLoader for validation data.
        device: Device on which to run evaluation.
        save_inference_samples: Whether to save sample images with drawn predictions.
        logger: Logger for logging evaluation progress.
        confidence_threshold: Confidence threshold for object detection.
        return_loss: Whether to return the validation loss.
        save_dir: Directory to save inference samples in. If None, uses default directory.

    Returns:
        Validation loss if return_loss is True, otherwise 0.0.
    """
    model.eval()
    inference_samples_dir = (
        save_dir / "inference_samples" if save_dir else Path("inference_samples")
    )
    if save_inference_samples:
        inference_samples_dir.mkdir(parents=True, exist_ok=True)

    total_loss = 0.0
    total_detections = 0
    total_samples = 0

    with torch.no_grad():
        for i, (images, targets) in enumerate(val_loader):
            # Convert PIL images to tensors if needed
            if isinstance(images[0], Image.Image):
                images_tensor = [transforms.ToTensor()(img) for img in images]
                images_gpu = [img.to(device) for img in images_tensor]
            else:
                images_gpu = [img.to(device) for img in images]

            # Let the image processor handle all preprocessing including normalization
            encoding = image_processor(images_gpu, return_tensors="pt")
            pixel_values = encoding["pixel_values"].to(device)

            # Prepare labels for loss calculation if needed
            if return_loss:
                detr_targets = []
                for t in targets:
                    detr_targets.append(
                        {
                            "boxes": t["boxes"].to(device),
                            "class_labels": t["class_labels"].to(device),
                        }
                    )
                outputs = model(pixel_values=pixel_values, labels=detr_targets)
                loss = outputs.loss
                total_loss += loss.item()
            else:
                outputs = model(pixel_values=pixel_values)

            # Convert boxes back to [xmin, ymin, xmax, ymax] with post_process
            target_sizes = [(img.shape[-2], img.shape[-1]) for img in images_gpu]
            results = image_processor.post_process_object_detection(
                outputs=outputs,
                threshold=confidence_threshold,
                target_sizes=target_sizes,
            )

            for batch_idx, result in enumerate(results):
                boxes = result["boxes"]
                total_detections += len(boxes)
                total_samples += 1

                logger.info(f"[Val] Sample {i} - Found {len(boxes)} detections above threshold")
                if save_inference_samples and len(boxes) > 0:
                    # Convert tensor to PIL image for visualization
                    if isinstance(images[batch_idx], torch.Tensor):
                        img_pil = transforms.ToPILImage()(images[batch_idx].cpu())
                    else:
                        img_pil = images[batch_idx]
                    draw_boxes(img_pil, boxes, color="red", width=3)
                    out_path = inference_samples_dir / f"val_{i}_img{batch_idx}.jpg"
                    img_pil.save(out_path)
                    logger.info(f"Saved inference sample: {out_path}")

    # Calculate average metrics
    avg_detections = total_detections / total_samples if total_samples > 0 else 0
    logger.info(f"[Val] Average detections per image: {avg_detections:.2f}")

    if return_loss:
        avg_loss = total_loss / len(val_loader)
        logger.info(f"[Val] Average loss: {avg_loss:.4f}")
        return avg_loss

    return 0.0


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments for training.

    Returns:
        An argparse.Namespace object containing the parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Train YOLOS Object Detection Model")
    parser.add_argument(
        "--root_dir",
        type=str,
        default="data/PennFudanPed",
        help="Path to the dataset folder.",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs.")
    parser.add_argument("--batch_size", type=int, default=2, help="Training batch size.")
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate for non-backbone parameters.",
    )
    parser.add_argument(
        "--lr_backbone",
        type=float,
        default=1e-5,
        help="Learning rate for backbone parameters.",
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay.")
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./saved_yolos-tiny",
        help="Directory to save model and image processor.",
    )
    parser.add_argument(
        "--save_inference_samples",
        action="store_true",
        help="If True, saves inference sample images with drawn predictions.",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.1,
        help="Ratio of training steps to use for warmup.",
    )
    parser.add_argument(
        "--gradient_clip_val",
        type=float,
        default=1.0,
        help="Gradient clipping value.",
    )
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for object detection.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Number of epochs to wait before early stopping.",
    )
    parser.add_argument(
        "--checkpoint_frequency",
        type=int,
        default=1,
        help="Save checkpoint every N epochs.",
    )
    parser.add_argument(
        "--use_mixed_precision",
        action="store_true",
        help="Use mixed precision training (FP16).",
    )
    return parser.parse_args()


def main(args: argparse.Namespace | None = None) -> None:
    """
    Main training function that can be called from CLI scripts or as an entry point.

    Args:
        args: Parsed command line arguments. If None, will parse from sys.argv.
    """
    if args is None:
        args = parse_args()

    logger = setup_logging()
    logger.info(f"Starting training with args: {args}")

    # Set up data loaders
    train_loader, val_loader = get_data_loaders(args.root_dir, args.batch_size, logger)

    # Set up model and image processor
    model, image_processor = get_model_and_processor(num_labels=2)
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    model.to(device)

    # Configure optimizer with different learning rates for backbone and other parameters
    param_dicts = [
        {
            "params": [
                p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad
            ],
            "lr": args.lr,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad
            ],
            "lr": args.lr_backbone,
        },
    ]
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)

    # Calculate total training steps for scheduler
    num_training_steps = len(train_loader) * args.epochs
    num_warmup_steps = int(num_training_steps * args.warmup_ratio)

    # Create learning rate scheduler with warmup
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    logger.info(f"Total training steps: {num_training_steps}, Warmup steps: {num_warmup_steps}")

    # Training Loop with early stopping and checkpointing
    _ = train_model(
        model,
        image_processor,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        device,
        args.epochs,
        logger,
        args,
    )

    # Save Model & Processor
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(save_dir))
    image_processor.save_pretrained(str(save_dir))
    logger.info(f"Model & ImageProcessor saved to {save_dir}")

    # Final Evaluation on Validation Set
    evaluate_model(
        model,
        image_processor,
        val_loader,
        device,
        args.save_inference_samples,
        logger,
        confidence_threshold=args.confidence_threshold,
        return_loss=True,
        save_dir=Path(args.save_dir),
    )
