FROM python:3.7-slim

WORKDIR /app

# git is needed by src/ingest.py (it clones the capstone data repo)
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/app/src

EXPOSE 5000

CMD ["python", "src/app.py"]
