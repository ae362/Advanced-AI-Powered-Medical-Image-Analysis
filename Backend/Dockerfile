# Hugging Face Spaces / Render Docker deployment for Medical Image Analysis API (Django + PyTorch + OpenCV)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

# System libraries required by OpenCV and Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt && \
    pip install gunicorn

COPY . .

EXPOSE 7860

CMD ["sh", "-c", "python manage.py migrate --noinput && gunicorn medical_detector.wsgi:application --bind 0.0.0.0:${PORT:-7860} --workers 1 --timeout 180"]
