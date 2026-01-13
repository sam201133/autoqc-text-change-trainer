FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    openssh-server \
    rsync \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ /app/src/
COPY tools/ /app/tools/

# Copy entrypoint
COPY docker/start.sh /app/docker/start.sh
RUN chmod +x /app/docker/start.sh

# Default command
CMD ["/app/docker/start.sh"]
