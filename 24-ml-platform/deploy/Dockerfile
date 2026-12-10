# Image unique de la plateforme : serveur MLflow, service de prédiction, contrôleur et tâches (ingestion, entraînement).
# Contexte : deploy/build, préparé par `make image` (code des projets 19, 20 et 24).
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
COPY paquets /tmp/paquets
RUN pip install --no-cache-dir --no-deps --no-build-isolation \
      /tmp/paquets/taxi_eta /tmp/paquets/model_ci /tmp/paquets/mlplatform \
    && rm -rf /tmp/paquets
RUN useradd --uid 1000 --create-home app && mkdir -p /srv/work && chown app /srv/work
USER app
WORKDIR /srv
ENV PYTHONUNBUFFERED=1 MLFLOW_DISABLE_AGENT_HINT=1 GIT_PYTHON_REFRESH=quiet \
    PLATEFORME_WORK=/srv/work PLATEFORME_CACHE=/srv/work/cache
