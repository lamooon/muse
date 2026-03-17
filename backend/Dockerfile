FROM python:3.11-slim

# System dependencies for audio processing and score rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ffmpeg \
    fluidsynth \
    fluid-soundfont-gm \
    lilypond \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create media directory for job outputs
RUN mkdir -p /app/media/jobs

# Run migrations and collect static files
RUN python manage.py migrate --run-syncdb

EXPOSE 8000

CMD ["gunicorn", "muse_backend.wsgi:application", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "2", \
     "--timeout", "600", \
     "--access-logfile", "-"]
