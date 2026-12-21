# cleanfilter - CPU image with Intel QSV/VAAPI support (works on Unraid with /dev/dri)
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CLEANFILTER_CONFIG=/config \
    CLEANFILTER_LIBRARIES=/data \
    CLEANFILTER_OUTPUT_MODE=same-folder \
    CLEANFILTER_PORT=8787 \
    HF_HOME=/config/models \
    LIBVA_DRIVER_NAME=iHD

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libva2 libva-drm2 vainfo intel-media-va-driver fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU onnxruntime; for NVIDIA inference use Dockerfile.cuda
RUN pip install -r requirements.txt

COPY src/ ./src/
COPY config/ /app/config-defaults/
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh && mkdir -p /config /data

EXPOSE 8787
VOLUME ["/config", "/data"]
ENTRYPOINT ["/entrypoint.sh"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8787"]
