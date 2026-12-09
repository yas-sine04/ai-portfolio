"""Ablation sur le dev : regroupement quand le nombre de locuteurs est imposé (liaison moyenne, Ward,
k-moyennes sur empreintes normalisées). Résultat : 28,7 % / 14,7 % / 13,6 % de DER → k-moyennes retenu.

  PYTHONPATH=src python scripts/ablation_oracle_k.py
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from meeting import diarization as D, eval_diar as E
from meeting.config import DEV_MEETINGS
orig = D.cluster
def variant(kind):
    def cl(emb, threshold=0.7, n_speakers=None, min_cluster_frac=0.0):
        if n_speakers is None or len(emb) < 2:
            return orig(emb, threshold, n_speakers, min_cluster_frac)
        k = min(n_speakers, len(emb))
        x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        if kind == "average":
            return AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(emb)
        if kind == "ward":
            return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)
        if kind == "kmeans":
            return KMeans(k, n_init=10, random_state=0).fit_predict(x)
    return cl
for kind in ("average", "ward", "kmeans"):
    D.cluster = variant(kind)
    r = E.evaluate(DEV_MEETINGS, "oracle_k")
    print(kind, round(r["der"], 4), "confusion", round(r["confusion"], 4), flush=True)
