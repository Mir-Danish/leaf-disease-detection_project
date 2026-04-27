FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Reduce TensorFlow memory footprint
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV TF_ENABLE_ONEDNN_OPTS=0
ENV MALLOC_TRIM_THRESHOLD_=65536

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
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
