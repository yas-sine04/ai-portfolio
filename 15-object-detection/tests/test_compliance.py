from ppe.compliance import Box, image_scores, image_truth, report_people
from ppe.config import HELMET, NO_HELMET, NO_VEST, PERSON, VEST

PERSON_BOX = Box(PERSON, 0.9, 100, 100, 200, 400)          # tête : y 100-190, torse : y 145-310


def test_helmeted_and_vested_person_is_compliant():
    boxes = [PERSON_BOX, Box(HELMET, 0.8, 130, 95, 170, 130), Box(VEST, 0.7, 110, 170, 190, 280)]
    s = image_scores(boxes)
    assert s["casque_regle"] < 0.2 and s["gilet_regle"] < 0.3 and s["casque_directe"] == 0
    assert report_people(boxes)[0]["statut"] == "conforme"


def test_rule_flags_missing_helmet_even_without_no_helmet_class():
    boxes = [PERSON_BOX, Box(VEST, 0.7, 110, 170, 190, 280)]
    s = image_scores(boxes)
    assert s["casque_regle"] == 0.9 and s["casque_directe"] == 0 and s["casque_union"] == 0.9
    r = report_people(boxes)[0]
    assert r["casque"] == "non vu" and r["statut"] == "à vérifier"


def test_helmet_elsewhere_does_not_count():
    """Un casque tenu à la main (au niveau de la taille) n'est pas dans la zone de la tête."""
    boxes = [PERSON_BOX, Box(HELMET, 0.9, 150, 250, 190, 290)]
    assert image_scores(boxes)["casque_regle"] == 0.9


def test_direct_detection_and_truth():
    boxes = [PERSON_BOX, Box(NO_HELMET, 0.6, 130, 100, 170, 140), Box(NO_VEST, 0.5, 110, 170, 190, 280)]
    s = image_scores(boxes)
    assert s["casque_directe"] == 0.6 and s["gilet_directe"] == 0.5
    assert image_truth(boxes) == {"casque": True, "gilet": True}
    r = report_people(boxes, conf=0.4)[0]
    assert r["casque"] == "non" and r["gilet"] == "non" and r["statut"] == "infraction"
    # un seuil d'infraction plus strict que la confiance d'affichage
    assert report_people(boxes, conf=0.4, seuil_infraction=0.55)[0]["gilet"] == "non vu"
    assert image_scores([]) == {k: 0.0 for k in s}


def test_per_class_infraction_thresholds():
    boxes = [PERSON_BOX, Box(HELMET, 0.8, 130, 95, 170, 130), Box(NO_VEST, 0.3, 110, 170, 190, 280)]
    assert report_people(boxes, conf=0.4)[0]["statut"] == "à vérifier"
    r = report_people(boxes, conf=0.4, seuil_infraction={"casque": 0.35, "gilet": 0.27})[0]
    assert r["gilet"] == "non" and r["casque"] == "oui" and r["statut"] == "infraction"
