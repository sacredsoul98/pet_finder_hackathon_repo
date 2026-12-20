FROM python:3.13-slim

# libgomp1: OpenMP runtime that LightGBM needs
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ /app/backend/
# Trained model artifacts are baked into the image so one image is the whole service.
# Competition data is never copied in (see .dockerignore).
COPY artifacts/ /app/artifacts/

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

ENV LOS_ARTIFACT_DIR=/app/artifacts/los \
    PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
