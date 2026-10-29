FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        libopenslide0 \
        libglib2.0-0 \
        libgl1 \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/MOSAIC

COPY requirements.txt requirements-v2.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-v2.txt

COPY . .
RUN chmod +x scripts/run_v2_hest_cloud.sh

# Data, checkpoints and results are bind-mounted at runtime.
VOLUME ["/workspace/MOSAIC/data", "/workspace/MOSAIC/results"]

ENTRYPOINT ["bash", "scripts/run_v2_hest_cloud.sh"]
