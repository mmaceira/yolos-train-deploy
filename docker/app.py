"""
YOLOS Object Detection Flask API

This Flask application provides an HTTP API for object detection using a fine-tuned
YOLOS-tiny model.

Expected Input:
    - POST request to /predict endpoint
    - Form-data with 'image' field containing an image file
    - Supported image formats: JPEG, PNG, etc. (as supported by PIL)

Expected Output:
    - JSON response with the following structure:
      {
        "num_objects": <int>,
        "boxes": [[xmin, ymin, xmax, ymax], ...],  # List of bounding boxes
        "labels": [<int>, ...],                    # List of label IDs
        "scores": [<float>, ...]                   # List of confidence scores
      }
    - Bounding boxes are in [xmin, ymin, xmax, ymax] format
    - On error, returns JSON with "error" field and appropriate HTTP status code
"""

import io
import logging
import os

from flask import Flask, Response, jsonify, request
from PIL import Image

from yolos_train_deploy.inference import load_model, run_inference

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Flask app setup
app = Flask(__name__)

# -------------
#  MODEL LOADING
# -------------
# Load model from environment variable or use default
model_path = os.getenv("MODEL_PATH", "saved_yolos-tiny")
num_labels = int(os.getenv("NUM_LABELS", "2"))

try:
    logger.info(f"Loading model from: {model_path}")
    model, image_processor = load_model(model_path, num_labels=num_labels)
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}", exc_info=True)
    raise


# -------------
#  PREDICT ENDPOINT
# -------------
@app.route("/predict", methods=["POST"])  # type: ignore[misc]
def predict() -> Response | tuple[Response, int]:
    """
    Expects an image file in the 'image' field of the form-data.
    Optional query parameter 'threshold' (float, 0.0-1.0) for detection threshold.
    Returns bounding boxes, labels, and scores in JSON.
    """
    if "image" not in request.files:
        logger.warning("Request missing 'image' field")
        return jsonify({"error": "No image file provided"}), 400

    try:
        file = request.files["image"]
        if file.filename == "":
            logger.warning("No file selected in request")
            return jsonify({"error": "No file selected"}), 400

        # Get threshold from query parameter or use default
        threshold = float(request.args.get("threshold", 0.5))
        if not (0.0 <= threshold <= 1.0):
            logger.warning(f"Invalid threshold value: {threshold}")
            return jsonify({"error": "Threshold must be between 0.0 and 1.0"}), 400

        # Read image from the uploaded file
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        logger.info(f"Processing image: {file.filename}, size: {image.size}")

        # Run inference
        pred_boxes, pred_labels, pred_scores = run_inference(
            image, model, image_processor, threshold=threshold
        )
        logger.info(f"Detected {len(pred_boxes)} objects")

        # Create JSON-friendly response
        response = {
            "num_objects": len(pred_boxes),
            "boxes": pred_boxes,
            "labels": pred_labels,
            "scores": pred_scores,
        }
        return jsonify(response)
    except Exception as e:
        logger.error(f"Error during inference: {e}", exc_info=True)
        return jsonify({"error": f"Error processing image: {str(e)}"}), 500


# -------------
#  MAIN ENTRY POINT
# -------------
if __name__ == "__main__":
    # You can choose a different port if needed
    app.run(host="0.0.0.0", port=5000, debug=False)
