FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# tesseract with Russian: OCR of image pages when the index is built
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-rus \
    && rm -rf /var/lib/apt/lists/*

# torch CPU build first, so sentence-transformers does not pull the CUDA one (~2 GB less)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml ./
COPY mechanic ./mechanic
RUN pip install .

# The embedding model is baked into the image: the stand works without the internet.
ENV HF_HOME=/opt/hf EMBED_MODEL=intfloat/multilingual-e5-base
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('intfloat/multilingual-e5-base')"

# The fleet the mocks serve (mock/data, same file as theirs): not in git — run scripts/fetch_materials.py first
COPY mock/data ./mock/data
ENV DATA_DIR=/data VEHICLES_PATH=/app/mock/data/vehicles.json
EXPOSE 8000
CMD ["uvicorn", "mechanic.app:app", "--host", "0.0.0.0", "--port", "8000"]
