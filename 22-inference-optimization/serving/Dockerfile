# Service ONNX Runtime (contexte : serving/build, préparé par `python -m infer_opt package`)
FROM python:3.13-slim
COPY requirements.txt /tmp/requirements.txt
RUN --mount=type=secret,id=proxy_ca,required=false,mode=0444 \
    if [ -f /run/secrets/proxy_ca ]; then export PIP_CERT=/run/secrets/proxy_ca; fi; \
    pip install --no-cache-dir -r /tmp/requirements.txt
COPY service.py /srv/app/service.py
COPY model /srv/model
RUN useradd --uid 1000 --create-home app
USER app
WORKDIR /srv/app
ENV MODEL_DIR=/srv/model PYTHONUNBUFFERED=1 ORT_THREADS=4
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]
