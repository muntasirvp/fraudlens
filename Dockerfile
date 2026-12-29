FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY artifacts ./artifacts
RUN useradd app
USER app
EXPOSE 8000
CMD ["uvicorn", "fraudlens.api:app", "--host", "0.0.0.0", "--port", "8000"]
