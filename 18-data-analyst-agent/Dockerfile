# docker build -t data-analyst-agent .        (depuis 18-data-analyst-agent/)
# Les bases SQLite sont montées en volume (lecture seule) ; les CSV importés vont dans un volume dédié.
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/srv/app/src ANALYST_DB_DIR=/data/databases ANALYST_UPLOAD_DIR=/data/uploads \
    ANALYST_WEB_DIR=/srv/app/web MPLCONFIGDIR=/tmp/mpl
COPY requirements.txt /tmp/requirements.txt
# Secret optionnel `proxy_ca` : uniquement derrière un proxy TLS d'entreprise, jamais écrit dans l'image.
RUN --mount=type=secret,id=proxy_ca,required=false \
    if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi; \
    pip install -r /tmp/requirements.txt
COPY src /srv/app/src
COPY web /srv/app/web
RUN useradd --create-home --uid 1000 app && mkdir -p /data/uploads /srv/app/data && chown -R app /data/uploads /srv/app/data
USER app
WORKDIR /srv/app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health', timeout=4)"
CMD ["uvicorn", "analyst.api:app", "--host", "0.0.0.0", "--port", "8000"]
