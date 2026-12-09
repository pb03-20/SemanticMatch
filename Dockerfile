FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.hf

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app
WORKDIR /app

COPY pyproject.toml README.md ./
COPY semanticmatch ./semanticmatch
# Serving only needs the [ml] extra; training extras (MLflow etc.) stay out of the image.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[ml]" \
    && mkdir -p /app/data /app/models /app/.hf && chown -R app /app/data /app/.hf

USER app
# Fine-tuned models are mounted at /app/models (see docker-compose.yml).
ENV SEMANTICMATCH_DATA_DIR=/app/data/catalog
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1
CMD ["uvicorn", "semanticmatch.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
