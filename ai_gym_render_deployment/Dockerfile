FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 GYM_HOSTED=1 PORT=10000 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 libportaudio2 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir --only-binary=:all: -r requirements-deploy.txt && pip check
RUN useradd --create-home --uid 10001 gym
COPY --chown=gym:gym backend backend
COPY --chown=gym:gym frontend frontend
COPY --chown=gym:gym models models
COPY --chown=gym:gym data data
USER gym
EXPOSE 10000
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 2 --timeout 120 --access-logfile - --error-logfile - backend.app:app"]
