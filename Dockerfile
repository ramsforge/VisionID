FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VISIONID_DATA_DIR=/data \
    VISIONID_MODELS_DIR=/app/models

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
RUN pip install --upgrade pip \
    && pip install fastapi>=0.115.0 "uvicorn[standard]>=0.30.0" jinja2>=3.1.4 \
       python-multipart>=0.0.12 opencv-python-headless>=4.10.0 numpy>=1.26.0 \
       openpyxl>=3.1.2 cryptography>=42.0.0 argon2-cffi>=23.1.0 \
       itsdangerous>=2.2.0 qrcode>=7.4.2 pillow>=10.0.0

COPY models ./models
COPY src ./src
RUN pip install --no-deps . \
    && python -c "from pathlib import Path; from visionid.models_manager import ensure_models; ensure_models(Path('/app/models'))" \
    && mkdir -p /data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

CMD ["uvicorn", "--factory", "visionid.web.app:create_app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips=*"]
