# YOLOS Inference API - Docker

This directory contains a Dockerized Flask API for running inference on images using a YOLOS object detection model. The API accepts image uploads via POST requests and returns predictions including bounding boxes, labels, and confidence scores.

## Contents

- **app.py**: The Flask application exposing the `/predict` endpoint for inference
- **Dockerfile**: Instructions to build the Docker image with all required dependencies
- **requirements.txt**: List of Python dependencies including Flask, PyTorch, and Transformers
- **output_yolos_tiny/**: Directory containing the trained YOLOS model weights and configuration (located in the project root)

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) installed on your machine
- A trained YOLOS model in the `output_yolos_tiny/` directory in the project root (the Dockerfile will copy it into the container)
- (Optional) [Postman](https://www.postman.com/downloads/) or another HTTP client for testing the API

### Docker Permission Setup (Linux)

If you encounter a "permission denied" error when running Docker commands, you need to add your user to the `docker` group:

1. Add your user to the docker group:
   ```bash
   sudo usermod -aG docker $USER
   ```

2. **Option A - Immediate fix (no logout required)**: Activate the docker group in your current terminal session:
   ```bash
   newgrp docker
   ```
   This will start a new shell with the docker group active. You can then run Docker commands immediately.

3. **Option B - Permanent fix**: Log out and log back in (or restart your terminal session) for the changes to take effect permanently.

4. Verify the setup by running:
   ```bash
   docker ps
   ```

   If this command runs without errors, your permissions are correctly configured.

**Note**: 
- After adding yourself to the docker group, you should be able to run Docker commands without `sudo`.
- If you use `newgrp docker`, it only affects the current terminal session. For permanent access, log out and back in.
- If you still see permission errors after logging out/in, verify you're in the docker group with `groups` (should show `docker` in the list).

## Build

1. Navigate to the project root directory (not the `docker` directory):

   ```bash
   cd /path/to/yolos-train-deploy
   ```

2. Ensure your trained model is in the `output_yolos_tiny/` directory (the Dockerfile will copy it as `saved_yolos-tiny` in the container).

3. Build the Docker image from the project root:

   ```bash
   docker build -f docker/Dockerfile -t yolos-api .
   ```

   This command builds the image and tags it as `yolos-api`. The build process will:
   - Use Python 3.12 as the base image
   - Install all dependencies from `requirements.txt`
   - Copy the application code and model files
   - Expose port 5000 for the Flask API

## Run

1. Run the container by mapping the container's port 5000 to your host's port 5000:

   ```bash
   docker run -p 5000:5000 yolos-api
   ```

2. The Flask application will be accessible at [http://localhost:5000](http://localhost:5000).

3. To run in detached mode (background):

   ```bash
   docker run -d -p 5000:5000 --name yolos-api-container yolos-api
   ```

4. To stop the container:

   ```bash
   docker stop yolos-api-container
   ```

## API Parameters

The `/predict` endpoint accepts the following parameters:

### Required Parameters

- **`image`** (form-data, file): The image file to process. Supported formats: JPEG, PNG, etc. (as supported by PIL)

### Optional Query Parameters

- **`threshold`** (float, 0.0-1.0): Detection confidence threshold. Only detections with confidence scores above this threshold will be returned. Default: `0.5`

  Example: `?threshold=0.7` to only return detections with confidence ≥ 70%

## Example Request

### Using curl

Send a POST request with an image file:

```bash
curl -X POST http://localhost:5000/predict \
  -F "image=@/path/to/your/image.jpg"
```

With a custom threshold:

```bash
curl -X POST "http://localhost:5000/predict?threshold=0.7" \
  -F "image=@/path/to/your/image.jpg"
```

### Using Python requests

```python
import requests

url = "http://localhost:5000/predict"
with open("sample.jpg", "rb") as f:
    files = {"image": f}
    # Optional: add threshold parameter
    params = {"threshold": 0.7}  # Only return detections with confidence ≥ 70%
    response = requests.post(url, files=files, params=params)
    print(response.json())
```

### Using Postman

1. Open Postman and create a new **POST** request to:
   ```
   http://localhost:5000/predict
   ```
   (Optional: Add `?threshold=0.7` to the URL to set a custom confidence threshold)

2. In the **Body** tab, select **form-data**.

3. Add a key named `image` (type: File) and attach an image file from your computer.

4. Send the request.

## Response Format

If the inference is successful, the API will return a JSON response containing:

- `num_objects`: Number of detected objects (integer)
- `boxes`: List of bounding boxes in `[xmin, ymin, xmax, ymax]` format
- `labels`: List of predicted class labels (integers)
- `scores`: List of confidence scores (floats between 0 and 1)

**Example JSON Response:**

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

**Error Response:**

If an error occurs, the API returns a JSON error message:

```json
{
  "error": "No file part in request"
}
```

## Customization

### Changing the Model Path

Edit `app.py` and update the `model_path` variable:

```python
model_path = "path/to/your/model"
```

### Adjusting Detection Threshold

Modify the threshold in the `predict()` function in `app.py`:

```python
pred_boxes, pred_labels, pred_scores = run_inference(
    image, model, image_processor, threshold=0.6  # Change threshold here
)
```

### CPU vs. GPU

This Docker setup uses CPU-only inference by default. For GPU support:

1. Use a CUDA-enabled base image in the Dockerfile (e.g., `pytorch/pytorch:latest`)
2. Install CUDA-compatible PyTorch in `requirements.txt`
3. Run with GPU access:

   ```bash
   docker run --gpus all -p 5000:5000 yolos-api
   ```

### Debugging

For development, enable Flask's debug mode in `app.py`:

```python
app.run(host="0.0.0.0", port=5000, debug=True)
```

**Note**: Do not use `debug=True` in production environments.

### Changing the Port

To use a different port, modify both the Dockerfile `EXPOSE` directive and the `docker run` command:

```bash
docker run -p 8080:5000 yolos-api  # Maps host port 8080 to container port 5000
```

### Adding Dependencies

Add new Python packages to `docker/requirements.txt` and rebuild the image from the project root:

```bash
docker build -f docker/Dockerfile -t yolos-api .
```

## Troubleshooting

- **Model not found**: Ensure your trained model is in the `output_yolos_tiny/` directory in the project root
- **Port already in use**: Change the host port mapping: `docker run -p 5001:5000 yolos-api`
- **Out of memory**: Reduce batch size or use a smaller model variant
- **Slow inference**: Consider using GPU support or optimizing the model

**Note**: For Docker permission issues, see the [Docker Permission Setup (Linux)](#docker-permission-setup-linux) section in Prerequisites.

## Additional Notes

- The API expects image files in common formats (JPEG, PNG, etc.)
- Images are automatically converted to RGB format
- The model runs in evaluation mode (`model.eval()`) for consistent inference
- Bounding boxes are returned in absolute pixel coordinates `[xmin, ymin, xmax, ymax]`
