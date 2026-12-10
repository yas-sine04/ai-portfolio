# Image de runner pour exécuter le workflow localement avec act (https://github.com/nektos/act),
# à la place de l'image ubuntu-latest de GitHub : Python 3.13, Node (actions JavaScript), git, client Docker et buildx.
#   docker build -f ci/act-runner.Dockerfile -t act-runner-py313:local ci/
FROM python:3.13-slim
RUN --mount=type=secret,id=proxy_ca,required=false,mode=0444 \
    if [ -f /run/secrets/proxy_ca ]; then \
      sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources; \
      echo "Acquire::https::CaInfo \"/run/secrets/proxy_ca\";" > /etc/apt/apt.conf.d/99proxy-ca; \
    fi; \
    apt-get update && apt-get install -y --no-install-recommends nodejs git curl ca-certificates docker-cli docker-buildx libgomp1 \
    && rm -rf /var/lib/apt/lists/* && rm -f /etc/apt/apt.conf.d/99proxy-ca
