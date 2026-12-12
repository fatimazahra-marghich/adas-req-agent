"""Tests de l'étape 4 : regroupement sur une matrice choisie à la main + faux LLM."""
import numpy as np

from src.issues import cluster, summarize_group


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def complete(self, system, user, json_mode=False):
        return self.responses.pop(0)


# 4 anomalies : 0 et 1 se ressemblent, 2 et 3 se ressemblent.
SIM = np.array([
    [1.0, 0.9, 0.1, 0.2],
    [0.9, 1.0, 0.2, 0.1],
    [0.1, 0.2, 1.0, 0.8],
    [0.2, 0.1, 0.8, 1.0],
])


def normalise(groups):
    return sorted(sorted(g) for g in groups)


def test_deux_groupes():
    assert normalise(cluster(SIM, threshold=0.5)) == [[0, 1], [2, 3]]


def test_seuil_tres_haut_aucun_regroupement():
    assert normalise(cluster(SIM, threshold=0.95)) == [[0], [1], [2], [3]]


def test_seuil_tres_bas_un_seul_groupe():
    assert normalise(cluster(SIM, threshold=0.0)) == [[0, 1, 2, 3]]


def test_pas_d_effet_chaine():
    # 0-1 proches, 1-2 proches, mais 0-2 très différents : la moyenne refuse de tout fusionner.
    sim = np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.7], [0.0, 0.7, 1.0]])
    assert normalise(cluster(sim, threshold=0.6)) == [[0, 1], [2]]


def test_resume_du_llm():
    issues = [{"id": "A", "titre": "t", "description": "d"}]
    assert summarize_group(issues, FakeLLM(['{"resume": "AEB : freinage fantôme"}'])) == "AEB : freinage fantôme"


def test_resume_json_invalide():
    issues = [{"id": "A", "titre": "t", "description": "d"}]
    assert summarize_group(issues, FakeLLM(["oups", "{}"])) == "(résumé indisponible)"
