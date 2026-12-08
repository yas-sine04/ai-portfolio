# Build depuis ce dossier :  docker build -t meteo-mcp .
# Transport Streamable HTTP sur le port 8000 (point d'entrée /mcp). Aucune donnée ni clé dans l'image.
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY src ./src
# Secret optionnel `proxy_ca` : uniquement derrière un proxy TLS d'entreprise, jamais écrit dans l'image.
RUN --mount=type=secret,id=proxy_ca,required=false \
    if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi; \
    pip install -r requirements.txt && pip install --no-deps . \
    && useradd --create-home --uid 1000 mcp
USER mcp
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s \
    CMD python -c "import socket; socket.create_connection(('127.0.0.1', 8000), 2)"
CMD ["meteo-mcp", "--http", "--host", "0.0.0.0", "--port", "8000"]
