# Build depuis la racine du dépôt :
#   docker build -f 12-doc-assistant/Dockerfile -t doc-assistant .
#
# Multi-étapes : dépendances installées dans l'image complète, puis seul le venv est copié dans une
# image slim. Le code des projets 07 (génération), 08 (récupération) et 12 (API) est copié en
# conservant l'arborescence du dépôt ; les données et les modèles sont montés en volumes.
FROM python:3.13 AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY 12-doc-assistant/requirements.txt /tmp/requirements.txt
# Secret optionnel `proxy_ca` : uniquement derrière un proxy TLS d'entreprise, jamais écrit dans l'image.
RUN --mount=type=secret,id=proxy_ca,required=false \
    if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi; \
    pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r /tmp/requirements.txt


FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/srv/repo/07-rag-chatbot/src:/srv/repo/08-advanced-rag/src:/srv/repo/12-doc-assistant/src \
    HF_HOME=/cache/hf USAGE_DB=/srv/state/usage.sqlite TOKENIZERS_PARALLELISM=false
COPY --from=builder /opt/venv /opt/venv
COPY 07-rag-chatbot/src /srv/repo/07-rag-chatbot/src
COPY 08-advanced-rag/src /srv/repo/08-advanced-rag/src
COPY 12-doc-assistant/src /srv/repo/12-doc-assistant/src
RUN useradd --create-home --uid 1000 api && mkdir -p /srv/state /cache/hf /srv/repo/data \
    && chown -R api /srv/state /cache/hf /srv/repo/data
USER api
WORKDIR /srv
EXPOSE 8000
# Le démarrage charge l'index (et télécharge les modèles d'embedding au premier lancement).
HEALTHCHECK --interval=15s --timeout=5s --start-period=300s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "docassist.api:app", "--host", "0.0.0.0", "--port", "8000"]
