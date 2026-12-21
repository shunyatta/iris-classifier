
FROM python:3.13-slim

WORKDIR /app

RUN pip install --no-cache-dir poetry

# Copy project configuration and source code
COPY pyproject.toml poetry.lock README.md ./
COPY src/ ./src/

# Install dependencies and the project
RUN poetry config virtualenvs.create false \
    && poetry install --no-interaction --no-ansi

# Copy trained model
COPY outputs/ ./outputs/

EXPOSE 8000

CMD ["uvicorn", "iris_classifier.api:app", "--host", "0.0.0.0", "--port", "8000"]
