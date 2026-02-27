FROM python:3.8-bullseye

ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Copy requirements first for caching
COPY requirements.txt .

# Install system dependencies
# Core dependencies for OpenCV and scientific computing
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    # OpenCV dependencies
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    # Build tools (needed for compiling Python packages)
    build-essential \
    cmake \
    gfortran \
    # Additional libraries often needed for scientific packages
    libblas-dev \
    liblapack-dev \
    libatlas-base-dev \
    # Git (if you need to clone repos)
    git \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

CMD ["tail", "-f", "/dev/null"]
