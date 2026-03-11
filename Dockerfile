FROM python:3.12-slim AS base

# Prevent interactive prompts during package install
ENV DEBIAN_FRONTEND=noninteractive

# System dependencies for OpenCV, MediaPipe, and audio playback
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libusb-1.0-0 \
        pulseaudio-utils \
        alsa-utils \
        v4l-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .
RUN pip install --no-cache-dir -e .

# Run headless by default inside Docker
ENTRYPOINT ["python", "-m", "eyeguard"]
CMD ["--headless"]
