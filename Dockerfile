FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr poppler-utils libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY data data
COPY pipeline pipeline
COPY policies policies
RUN python -m data.samples && useradd -m appuser && mkdir -p artifacts datasets && chown -R appuser artifacts
USER appuser
ENV APP_ENV=production MODEL_PROFILE=loan_default
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8000')+'/ready')"
# The data set is not baked into the image. Mount it at /srv/datasets/Loan_default.csv.
# First start trains the model (about 5 minutes); later starts reuse the model in the artifacts volume.
# TRAIN_ARGS="--demo" trains on synthetic stand-in data instead (CI smoke test only).
CMD ["sh", "-c", "python -m pipeline.run --if-missing ${TRAIN_ARGS:-} && exec uvicorn app.api:app --host 0.0.0.0 --port ${PORT:-8000} --no-access-log"]
