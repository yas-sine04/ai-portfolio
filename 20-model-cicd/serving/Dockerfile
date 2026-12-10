# Image de service du modèle. Construite par la CI après la porte de promotion :
#   python -m model_ci export --alias candidat      (télécharge le modèle du registre dans serving/model)
#   docker build -f serving/Dockerfile -t duree-course-taxi:<version> .      (depuis 20-model-cicd/)
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_DIR=/srv/model MLFLOW_DISABLE_AGENT_HINT=1
# LightGBM a besoin d'OpenMP (libgomp). Secret optionnel `proxy_ca` : uniquement derrière un proxy TLS
# d'entreprise ; il n'est jamais écrit dans l'image.
RUN --mount=type=secret,id=proxy_ca,required=false,mode=0444 \
    if [ -f /run/secrets/proxy_ca ]; then \
      sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources; \
      echo "Acquire::https::CaInfo \"/run/secrets/proxy_ca\";" > /etc/apt/apt.conf.d/99proxy-ca; \
    fi; \
    apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/* \
    && rm -f /etc/apt/apt.conf.d/99proxy-ca
COPY serving/requirements.txt /tmp/requirements.txt
RUN --mount=type=secret,id=proxy_ca,required=false \
    if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi; \
    pip install -r /tmp/requirements.txt
COPY serving/model /srv/model
COPY src/model_ci/serve.py /srv/app/serve.py
RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /srv/app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
