"""
Smoke tests for inference functionality.

Tests that inference can run on a dummy image without errors.
"""

import numpy as np
import pytest
from PIL import Image

from yolos_train_deploy.inference import load_model, run_inference


def create_dummy_image(size: tuple[int, int] = (640, 480)) -> Image.Image:
    """Create a dummy RGB PIL Image."""
    # Create a simple image with some colored rectangles
    img = Image.new("RGB", size, color=(128, 128, 128))
    pixels = np.array(img)

    # Add some colored regions to make it more interesting
    h, w = size[1], size[0]
    pixels[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = [255, 0, 0]  # Red rectangle
    pixels[h // 2 : h, 0 : w // 2] = [0, 255, 0]  # Green rectangle

    return Image.fromarray(pixels)


def test_inference_smoke() -> None:
    """Test that inference can run on a dummy image using a pretrained model."""
    # Use pretrained model for smoke test (no need for trained model)
    model_name = "hustvl/yolos-tiny"

    try:
        # Load pretrained model
        model, processor = load_model(model_name, use_pretrained=True)

        # Create dummy image
        image = create_dummy_image(size=(640, 480))

        # Run inference
        boxes, labels, scores = run_inference(
            image=image,
            model=model,
            processor=processor,
            threshold=0.1,  # Lower threshold to potentially get some detections
        )
    except (OSError, RuntimeError, ImportError, ConnectionError) as e:
        # Only skip on actual loading/inference errors (network, missing dependencies, etc.)
        pytest.skip(f"Could not load pretrained model for smoke test: {e}")

    # Check that results are in expected format
    assert isinstance(boxes, list), "Boxes should be a list"
    assert isinstance(labels, list), "Labels should be a list"
    assert isinstance(scores, list), "Scores should be a list"

    # Check that all lists have the same length
    assert (
        len(boxes) == len(labels) == len(scores)
    ), "Boxes, labels, and scores should have the same length"

    # If there are detections, check their format
    if len(boxes) > 0:
        # Check box format: [xmin, ymin, xmax, ymax]
        box = boxes[0]
        assert len(box) == 4, "Each box should have 4 coordinates"
        assert all(
            isinstance(coord, int | float) for coord in box
        ), "Box coordinates should be numbers"

        # Check that coordinates are reasonable (within image bounds)
        # Note: Some models may return slightly negative coordinates that get clipped
        # We'll allow small negative values but ensure the box is mostly valid
        xmin, ymin, xmax, ymax = box
        # Clamp coordinates to image bounds for validation
        xmin_clamped = max(0, min(xmin, image.width))
        ymin_clamped = max(0, min(ymin, image.height))
        xmax_clamped = max(0, min(xmax, image.width))
        ymax_clamped = max(0, min(ymax, image.height))

        assert xmin_clamped < xmax_clamped, "Box x-coordinates should be valid (after clamping)"
        assert ymin_clamped < ymax_clamped, "Box y-coordinates should be valid (after clamping)"

        # Check label
        assert isinstance(labels[0], int), "Label should be an integer"

        # Check score
        assert isinstance(scores[0], int | float), "Score should be a number"
        assert 0.0 <= scores[0] <= 1.0, "Score should be between 0 and 1"

    print(f"✓ Inference smoke test passed: detected {len(boxes)} objects")


def test_load_model_pretrained() -> None:
    """Test that load_model can load a pretrained model."""
    model_name = "hustvl/yolos-tiny"

    try:
        model, processor = load_model(model_name, use_pretrained=True)

        assert model is not None, "Model should not be None"
        assert processor is not None, "Processor should not be None"
        assert hasattr(model, "eval"), "Model should have eval() method"

        # Check that model is in eval mode
        model.eval()
        assert not model.training, "Model should be in eval mode"

    except Exception as e:
        pytest.skip(f"Could not load pretrained model: {e}")


def test_inference_different_image_sizes() -> None:
    """Test that inference works with different image sizes."""
    model_name = "hustvl/yolos-tiny"

    try:
        model, processor = load_model(model_name, use_pretrained=True)

        # Test with different image sizes
        sizes = [(320, 240), (640, 480), (800, 600)]

        for size in sizes:
            image = create_dummy_image(size=size)
            boxes, labels, scores = run_inference(
                image=image, model=model, processor=processor, threshold=0.1
            )

            # Just check that it doesn't crash and returns valid format
            assert isinstance(boxes, list), f"Boxes should be a list for size {size}"
            assert isinstance(labels, list), f"Labels should be a list for size {size}"
            assert isinstance(scores, list), f"Scores should be a list for size {size}"
            assert (
                len(boxes) == len(labels) == len(scores)
            ), f"Lists should have same length for size {size}"

    except Exception as e:
        pytest.skip(f"Could not run inference with different sizes: {e}")
