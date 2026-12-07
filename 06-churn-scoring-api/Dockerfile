# Build depuis la racine du dépôt :
#   docker build -f 06-churn-scoring-api/Dockerfile -t churn-api .
#
# Multi-étapes : on installe les dépendances dans l'image complète (qui contient libgomp, requis par
# LightGBM), puis on ne copie que le venv et la bibliothèque dans une image slim (~3x plus petite).
FROM python:3.13 AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv && mkdir -p /opt/runtime-libs \
    && cp -L "$(gcc -print-file-name=libgomp.so.1)" /opt/runtime-libs/
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /build
COPY 06-churn-scoring-api/requirements.txt .
# Secret optionnel `proxy_ca` : uniquement derrière un proxy TLS d'entreprise, jamais écrit dans l'image.
RUN --mount=type=secret,id=proxy_ca,required=false \
    if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi; \
    pip install -r requirements.txt
# Code des projets 01 (préprocessing) et 04 (explicabilité), réutilisés tels quels
COPY 01-churn-prediction/pyproject.toml 01-churn-prediction/
COPY 01-churn-prediction/src 01-churn-prediction/src
COPY 04-churn-explainability/pyproject.toml 04-churn-explainability/
COPY 04-churn-explainability/src 04-churn-explainability/src
COPY 06-churn-scoring-api/pyproject.toml 06-churn-scoring-api/
COPY 06-churn-scoring-api/app 06-churn-scoring-api/app
RUN pip install --no-deps ./01-churn-prediction ./04-churn-explainability ./06-churn-scoring-api


FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH=/opt/venv/bin:$PATH \
    MODEL_PATH=/srv/models/churn_model.joblib MPLCONFIGDIR=/tmp
COPY --from=builder /opt/runtime-libs/ /usr/local/lib/
RUN ldconfig
COPY --from=builder /opt/venv /opt/venv
COPY 06-churn-scoring-api/models /srv/models
RUN useradd --create-home --uid 1000 api
USER api
WORKDIR /srv
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
