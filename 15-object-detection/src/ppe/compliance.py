"""Conformité EPI à partir des boîtes détectées.

Deux façons de signaler une infraction « sans casque » (idem pour le gilet) :
  - directe : le détecteur a vu une tête nue (classe no-helmet) ;
  - par règle : une personne est détectée et aucun casque ne se trouve dans la zone de sa tête.
La classe no-helmet est rare dans les données (94 boîtes d'entraînement contre 2 116 casques) : la
règle s'appuie sur des classes fréquentes, donc mieux apprises. On compare les deux, et leur union.

Une boîte = (classe, confiance, x1, y1, x2, y2) en pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import HELMET, NO_HELMET, NO_VEST, PERSON, VEST

HEAD_FRAC = 0.30           # tête = 30 % supérieurs de la boîte personne
TORSO = (0.15, 0.70)       # torse = de 15 % à 70 % de la hauteur


@dataclass
class Box:
    cls: int
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self):
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


def _inside(pt, region) -> bool:
    x, y = pt
    x1, y1, x2, y2 = region
    return x1 <= x <= x2 and y1 <= y <= y2


def head_region(p: Box, margin: float = 0.15):
    w, h = p.x2 - p.x1, p.y2 - p.y1
    return (p.x1 - margin * w, p.y1 - margin * h, p.x2 + margin * w, p.y1 + HEAD_FRAC * h)


def torso_region(p: Box):
    h = p.y2 - p.y1
    return (p.x1, p.y1 + TORSO[0] * h, p.x2, p.y1 + TORSO[1] * h)


def person_status(p: Box, boxes: list[Box]) -> dict:
    """Pour une personne : meilleure confiance de casque / tête nue / gilet / sans gilet dans sa zone."""
    def best(cls, region):
        return max((b.conf for b in boxes if b.cls == cls and _inside(b.center, region)), default=0.0)
    head, torso = head_region(p), torso_region(p)
    return {"helmet": best(HELMET, head), "no_helmet": best(NO_HELMET, head),
            "vest": best(VEST, torso), "no_vest": best(NO_VEST, torso)}


def image_scores(boxes: list[Box]) -> dict:
    """Scores d'infraction de l'image (plus haut = plus probable), par méthode.

    règle : max sur les personnes de conf(personne) × (1 − conf du meilleur casque dans sa tête).
    """
    persons = [b for b in boxes if b.cls == PERSON]
    statuses = [(p, person_status(p, boxes)) for p in persons]
    direct_h = max((b.conf for b in boxes if b.cls == NO_HELMET), default=0.0)
    direct_v = max((b.conf for b in boxes if b.cls == NO_VEST), default=0.0)
    rule_h = max((p.conf * (1 - s["helmet"]) for p, s in statuses), default=0.0)
    rule_v = max((p.conf * (1 - s["vest"]) for p, s in statuses), default=0.0)
    return {"casque_directe": direct_h, "casque_regle": rule_h, "casque_union": max(direct_h, rule_h),
            "gilet_directe": direct_v, "gilet_regle": rule_v, "gilet_union": max(direct_v, rule_v)}


def image_truth(gt: list[Box]) -> dict:
    """Vérité terrain au niveau image : au moins une tête nue / un torse sans gilet annoté."""
    return {"casque": any(b.cls == NO_HELMET for b in gt), "gilet": any(b.cls == NO_VEST for b in gt)}


def infraction_thresholds(conf: float, seuil_infraction: float | dict | None) -> dict[int, float]:
    """Seuil de confiance par classe « infraction » : un nombre, {"casque": .., "gilet": ..} ou conf."""
    if seuil_infraction is None:
        return {NO_HELMET: conf, NO_VEST: conf}
    if isinstance(seuil_infraction, dict):
        return {NO_HELMET: seuil_infraction["casque"], NO_VEST: seuil_infraction["gilet"]}
    return {NO_HELMET: seuil_infraction, NO_VEST: seuil_infraction}


def report_people(boxes: list[Box], conf: float = 0.4, seuil_infraction: float | dict | None = None) -> list[dict]:
    """Bilan par personne détectée (démo), cohérent avec la méthode évaluée (détection directe).

    - « infraction » : une tête nue ou un torse sans gilet est détecté dans la zone de la personne
      (confiance ≥ seuil d'infraction de la classe, par défaut conf) ;
    - « conforme » : casque et gilet détectés ;
    - « à vérifier » : aucune infraction vue, mais le casque ou le gilet n'est pas vu (souvent un
      oubli d'annotation ou une occlusion, voir reports/verification_visuelle.md).
    """
    seuil = infraction_thresholds(conf, seuil_infraction)
    out = []
    for p in (b for b in boxes if b.cls == PERSON and b.conf >= conf):
        s = person_status(p, boxes)
        casque = "non" if s["no_helmet"] >= seuil[NO_HELMET] else ("oui" if s["helmet"] >= conf else "non vu")
        gilet = "non" if s["no_vest"] >= seuil[NO_VEST] else ("oui" if s["vest"] >= conf else "non vu")
        if "non" in (casque, gilet):
            statut = "infraction"
        elif casque == gilet == "oui":
            statut = "conforme"
        else:
            statut = "à vérifier"
        out.append({"boite": [round(v) for v in (p.x1, p.y1, p.x2, p.y2)], "confiance": round(p.conf, 2),
                    "casque": casque, "gilet": gilet, "statut": statut})
    return out
