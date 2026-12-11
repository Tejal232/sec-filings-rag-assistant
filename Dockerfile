# CPU-only production image for the online API (hybrid retrieval + rerank +
# generation client). For a retrieval-only slim image, drop the [ml] extra and
# point LLM_BASE_URL at an external inference endpoint.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache

WORKDIR /app

# Layer order: dependency manifests first for build-cache reuse.
COPY pyproject.toml requirements.txt README.md ./
RUN python -m pip install --upgrade pip \
 && pip install -r requirements.txt \
 && pip install --extra-index-url https://download.pytorch.org/whl/cpu \
      torch faiss-cpu "sentence-transformers>=3.0" "transformers>=4.41"

COPY src ./src
RUN pip install -e . --no-deps

RUN useradd -m app && mkdir -p /app/data /app/indexes /opt/hf-cache && chown -R app /app /opt/hf-cache
USER app

EXPOSE 8000

CMD ["uvicorn", "secrag.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
