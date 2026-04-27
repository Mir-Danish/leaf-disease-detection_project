FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies for TensorFlow and OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create output directory for model downloads
RUN mkdir -p output

# Expose port (Render sets PORT env var)
EXPOSE 8000

# Start the server
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}
