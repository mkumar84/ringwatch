FROM python:3.13-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ringwatch ./ringwatch
# Deterministic build of synthetic data, frozen models, ring cases and the evaluation report
RUN python -m ringwatch.build --out artifacts --seed 7
ENV RINGWATCH_ARTIFACTS=/app/artifacts
EXPOSE 8000
CMD ["sh", "-c", "uvicorn ringwatch.service.api:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers"]
