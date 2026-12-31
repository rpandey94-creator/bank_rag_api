FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
ENV OLLAMA_URL=http://host.docker.internal:11434/api/generate
# Build the index on your machine first, then mount data/ and vector_db/
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
