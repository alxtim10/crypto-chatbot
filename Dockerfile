FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libpq5 postgresql-client \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml PROJECT_PLAN.md ./
COPY src/ ./src/
COPY config/ ./config/

RUN pip install --no-cache-dir -e .

ENTRYPOINT ["crypto-chatbot"]
