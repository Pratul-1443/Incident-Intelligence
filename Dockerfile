FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

RUN pip install --no-cache-dir uv
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY streamlit_app.py ./streamlit_app.py
RUN uv sync --frozen --no-dev

COPY models ./models
COPY knowledge_index ./knowledge_index
COPY Knowledge_base ./Knowledge_base

EXPOSE 8000
CMD sh -c "uv run uvicorn project.api:app --host 0.0.0.0 --port ${PORT:-8000}"
