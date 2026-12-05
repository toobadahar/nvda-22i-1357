FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MLFLOW_ALLOW_FILE_STORE=true MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app

# Dependency layer: changes only when pyproject.toml changes (layer caching)
COPY pyproject.toml .
RUN python -c "import tomllib; d=tomllib.load(open('pyproject.toml','rb'))['project']; \
print('\n'.join(d['dependencies'] + d['optional-dependencies']['dev']))" > /tmp/req.txt \
 && pip install -r /tmp/req.txt

COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY models ./seed_models

RUN useradd --create-home --uid 10001 app \
 && mkdir -p /evidence /models /data /mlruns \
 && chown -R app:app /app /evidence /models /data /mlruns
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"
CMD ["python", "-m", "src.main"]
