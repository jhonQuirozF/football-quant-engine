FROM python:3.11-slim

# Required system library for LightGBM / XGBoost on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install production Python dependencies
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# Copy application code and trained models
COPY config.py main.py ./
COPY src/ ./src/
COPY models/ ./models/

# Ensure data directory exists (mount Railway Volume here at /app/data)
RUN mkdir -p /app/data

ENV PYTHONUNBUFFERED=1
ENV PYTHONIOENCODING=utf-8

CMD ["python", "-u", "main.py", "--live-monitor"]
