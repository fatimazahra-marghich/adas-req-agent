"""Tests des mesures de l'étape 6 sur de petits cas calculés à la main."""
from evaluate import eval_conflicts, eval_defects, eval_groups, prf


def test_prf():
    r = prf(tp=2, fp=1, fn=1)
    assert r["precision"] == 0.67 and r["rappel"] == 0.67 and r["f1"] == 0.67


def test_prf_sans_prediction():
    assert prf(0, 0, 3)["f1"] == 0.0


LABELS = [
    {"id": "R1", "statut": "ok", "type_defaut": "aucun", "conflit_avec": ""},
    {"id": "R2", "statut": "defaut", "type_defaut": "floue", "conflit_avec": ""},
    {"id": "R3", "statut": "defaut", "type_defaut": "incomplete", "conflit_avec": ""},
    {"id": "R4", "statut": "defaut", "type_defaut": "contradictoire", "conflit_avec": "R1"},
]


def test_defauts():
    checks = {
        "R1": {"statut": "defaut", "type_defaut": "floue"},       # fausse alerte
        "R2": {"statut": "defaut", "type_defaut": "non_testable"},  # trouvé, mauvais type
        "R3": {"statut": "ok", "type_defaut": "aucun"},           # manqué
        "R4": {"statut": "ok", "type_defaut": "aucun"},           # exclu (contradiction)
    }
    r = eval_defects(checks, LABELS)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)
    assert r["nb_exigences"] == 3
    assert r["type_correct"] == "0/1"
    assert len(r["erreurs"]) == 3


def test_contradictions_ordre_indifferent():
    r = eval_conflicts([("R4", "R1"), ("R2", "R3")], LABELS)  # R4/R1 dans l'autre sens
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 0)


def test_groupes():
    truth = {"A": "G1", "B": "G1", "C": "G2", "D": "G3"}
    predicted = [["A", "B", "C"], ["D"]]  # C ajouté à tort au groupe G1
    r = eval_groups(predicted, truth)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 2, 0)
    assert r["groupes_parfaits"] == "1/3"  # seul G3 (D seul) est exactement retrouvé
