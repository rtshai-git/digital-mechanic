FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml ./
COPY mechanic ./mechanic
RUN pip install .

ENV DATA_DIR=/data
EXPOSE 8000
CMD ["uvicorn", "mechanic.app:app", "--host", "0.0.0.0", "--port", "8000"]
