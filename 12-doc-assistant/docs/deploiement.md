# Déploiement

L'assistant se compose de deux services : le **serveur LLM** (llama.cpp, API compatible OpenAI) et
l'**API** (FastAPI, qui sert aussi l'interface web). Toute la configuration passe par des variables
d'environnement.

## 1. Une machine virtuelle avec Docker (le plus simple)

Ressources testées : 4 vCPU, 16 Go de RAM, sans GPU. Disque mesuré : **7,2 Go** en fonctionnement
(image de l'API 2,4 Go, image llama.cpp 1,2 Go, modèle GGUF 2,5 Go, modèles d'embedding et de
reranking 0,9 Go, corpus et caches 0,1 Go), plus environ 10 Go de cache pendant la construction de
l'image (récupérables avec `docker builder prune`).

```bash
git clone <dépôt> && cd ai-portfolio
bash scripts/download_data.sh                  # corpus (et autres données du portfolio)
bash scripts/start_llm.sh --download-only      # modèle GGUF (2,5 Go)
cd 12-doc-assistant && docker compose up -d --build
curl -s localhost:8000/health                  # {"status": "ok", ...}
```

Au premier démarrage, l'API télécharge les modèles d'embedding (E5) et de reranking (MiniLM) dans le
volume `hf-cache`, puis calcule les embeddings du corpus s'ils ne sont pas déjà en cache dans `data/`
(quelques minutes sur CPU). Ensuite, avec `HF_HUB_OFFLINE=1` (aucun appel réseau au démarrage),
l'API est prête en **13 s** (mesuré). Pour réutiliser un cache Hugging Face existant sur la machine :
`HF_CACHE=~/.cache/huggingface HF_HUB_OFFLINE=1 docker compose up -d`.

**Exposition sur Internet.** Placer un reverse proxy devant le port 8000 pour le HTTPS, par exemple
Caddy (`reverse_proxy localhost:8000`, certificat automatique). Garder le port 8080 du LLM fermé :
seule l'API doit pouvoir l'appeler (c'est le cas dans `docker-compose.yml`, qui ne publie pas ce port).
Le proxy doit laisser passer le streaming : pas de mise en tampon pour `/api/ask/stream` (l'API envoie
déjà l'en-tête `X-Accel-Buffering: no`, reconnu par nginx).

## 2. Remplacer le LLM local par une API hébergée

La latence est dominée par le LLM sur CPU : 25 à 40 s par réponse, dont environ 13 s avant le
premier mot (lecture du prompt de ~1 300 tokens), contre ~1 s pour la recherche (mesures sur des
questions nouvelles). Pour la réduire sans
toucher au code, pointer l'API vers n'importe quel service compatible OpenAI (vLLM sur GPU, ou un
fournisseur hébergé) dans un fichier `.env` non versionné :

```bash
LLM_BASE_URL=https://<fournisseur>/v1
LLM_MODEL=<nom-du-modèle>
LLM_API_KEY=<clé>                 # jamais dans le dépôt ni dans l'image
PRICE_PER_MTOK_IN=<prix>          # facultatif : coût estimé par requête dans /api/usage
PRICE_PER_MTOK_OUT=<prix>
```

puis supprimer le service `llm` du fichier compose (ou le laisser inutilisé). Après tout changement
de modèle ou de prompt, relancer le test de non-régression (`make regression`) avant la mise en ligne.

## 3. Avant une vraie mise en production

- **Authentification et quotas** : l'API est ouverte. Ajouter une clé par client ou un SSO au niveau
  du reverse proxy, et une limite de débit (une question mobilise plusieurs secondes de calcul).
- **Supervision** : `/metrics` expose les compteurs de requêtes (réponse, refus, erreur), la latence
  (histogramme) et les tokens consommés, au format Prometheus. Alerter sur le taux d'erreurs, sur la
  latence p95 et sur une hausse anormale du taux de refus, qui signale souvent un problème d'index.
- **Données personnelles** : le journal d'usage ne stocke pas le texte des questions (seulement une
  empreinte et la longueur). Si l'on veut analyser les questions pour améliorer le corpus, il faut
  une base légale, une durée de conservation et une information des utilisateurs (RGPD).
- **Mise à jour du corpus** : relancer le téléchargement, puis supprimer les caches
  (`data/processed/rag/documents.jsonl` et `data/processed/advrag/`). Le cache d'embeddings est indexé
  par la position des passages et non par leur texte : une fiche modifiée sans changement de longueur
  ne serait pas détectée.
