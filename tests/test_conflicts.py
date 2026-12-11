"""Tests de l'étape 3 avec un faux LLM et un faux Embedder (pas de clé, pas de téléchargement)."""
import numpy as np
import pytest

from src.conflicts import candidate_pairs, judge_pair


class FakeEmbedder:
    """Donne à chaque texte un vecteur fixe choisi à la main."""

    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, texts):
        return np.array([self.vectors[t] for t in texts])


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)

    def complete(self, system, user, json_mode=False):
        return self.responses.pop(0)


REQS = [
    {"id": "X-1", "fonction": "AEB", "texte": "vitesse 80"},
    {"id": "X-2", "fonction": "AEB", "texte": "vitesse 60"},
    {"id": "X-3", "fonction": "AEB", "texte": "alerte sonore"},
    {"id": "Y-1", "fonction": "ACC", "texte": "distance"},
]
VECTORS = {
    "vitesse 80": [1.0, 0.0], "vitesse 60": [0.9, 0.1],  # très proches
    "alerte sonore": [0.0, 1.0], "distance": [1.0, 0.0],
}


def test_paires_dans_la_meme_fonction_seulement():
    pairs = candidate_pairs(REQS, FakeEmbedder(VECTORS), top_k=10)
    for p in pairs:
        assert p["a"]["fonction"] == p["b"]["fonction"]
    assert len(pairs) == 3  # AEB : 3 paires ; ACC : 1 seule exigence -> 0 paire


def test_paire_la_plus_proche_en_premier():
    pairs = candidate_pairs(REQS, FakeEmbedder(VECTORS), top_k=1)
    assert {pairs[0]["a"]["id"], pairs[0]["b"]["id"]} == {"X-1", "X-2"}


def test_jugement_du_llm():
    llm = FakeLLM(['{"contradiction": true, "explication": "80 et 60 km/h"}'])
    assert judge_pair(REQS[0], REQS[1], llm).contradiction is True


def test_jugement_json_invalide():
    with pytest.raises(ValueError):
        judge_pair(REQS[0], REQS[1], FakeLLM(["oups", '{"contradiction": "peut-etre"}']))
