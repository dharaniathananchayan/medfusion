# 100% Free Deployment Dockerfile (Hugging Face Spaces & Render Compatible)
FROM python:3.10-slim

# System dependencies for OpenCV & Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

WORKDIR $HOME/app

# Install lightweight CPU-only PyTorch & dependencies
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        fastapi uvicorn python-multipart pydantic requests pillow numpy pydicom \
        opencv-python-headless torch torchvision open-clip-torch transformers \
        huggingface-hub langchain langchain-core

# Copy project source
COPY --chown=user . .

# Ensure upload directories exist
RUN mkdir -p uploads/images uploads/reports

# Hugging Face Spaces uses port 7860 by default; Render injects $PORT
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
