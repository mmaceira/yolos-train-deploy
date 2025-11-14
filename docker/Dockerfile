FROM python:3.12-slim

WORKDIR /app

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# (optional) system deps for Pillow / OpenCV if you need them
# RUN apt-get update && apt-get install -y --no-install-recommends \
#     libgl1-mesa-glx && \
#     rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY docker/requirements.txt .

RUN uv pip install --system --no-cache-dir -r requirements.txt

# Copy the application code
COPY docker/app.py .

# Copy the yolos_train_deploy package
COPY yolos_train_deploy ./yolos_train_deploy

# Copy the model directory (output_yolos_tiny) as saved_yolos-tiny to match app.py expectations
COPY output_yolos_tiny ./saved_yolos-tiny

EXPOSE 5000

CMD ["python", "app.py"]

