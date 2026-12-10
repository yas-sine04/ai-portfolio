# Service de prédiction instrumenté (contexte : monitoring/service/build, préparé par `python -m drift_monitor export`)
FROM python:3.13-slim
RUN --mount=type=secret,id=proxy_ca,required=false,mode=0444 \
    if [ -f /run/secrets/proxy_ca ]; then \
      sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources; \
      echo "Acquire::https::CaInfo \"/run/secrets/proxy_ca\";" > /etc/apt/apt.conf.d/99proxy-ca; \
    fi; \
    apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && rm -f /etc/apt/apt.conf.d/99proxy-ca
COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=secret,id=proxy_ca,required=false,mode=0444 \
    if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi; \
    pip install --no-cache-dir -r /tmp/requirements.txt
COPY taxi_eta /srv/app/taxi_eta
COPY service.py /srv/app/service.py
COPY model /srv/model
RUN useradd --uid 1000 --create-home app
USER app
WORKDIR /srv/app
ENV MODEL_DIR=/srv/model PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]
