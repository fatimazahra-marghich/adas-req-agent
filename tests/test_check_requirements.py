"""Tests de l'étape 2 avec un LLM simulé : aucune clé API nécessaire."""
import json

import pytest
from pydantic import ValidationError

from src.check_requirements import RequirementCheck, check_requirement, load_requirements


class FakeLLM:
    """Faux LLM : renvoie, dans l'ordre, les réponses qu'on lui donne."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def complete(self, system, user, json_mode=False):
        self.calls += 1
        return self.responses.pop(0)


GOOD = json.dumps({
    "id": "AEB-03", "statut": "defaut", "type_defaut": "floue",
    "explication": "« rapidement » n'est pas mesurable.",
    "reformulation": "Le système AEB doit freiner avec au moins 6 m/s² en moins de 0,5 s ...",
    "cas_de_test": ["Piéton à 20 m à 30 km/h : mesurer la décélération."],
})


def test_reponse_valide():
    result = check_requirement("AEB-03", "texte", FakeLLM([GOOD]))
    assert result.statut == "defaut"
    assert result.type_defaut == "floue"


def test_json_invalide_puis_corrige():
    llm = FakeLLM(["pas du json", GOOD])
    result = check_requirement("AEB-03", "texte", llm)
    assert llm.calls == 2  # le programme a bien redemandé au LLM
    assert result.type_defaut == "floue"


def test_json_invalide_deux_fois():
    with pytest.raises(ValueError):
        check_requirement("AEB-03", "texte", FakeLLM(["{}", "{}"]))


def test_pydantic_refuse_trois_cas_de_test():
    data = json.loads(GOOD)
    data["cas_de_test"] = ["a", "b", "c"]
    with pytest.raises(ValidationError):
        RequirementCheck(**data)


def test_pydantic_refuse_type_inconnu():
    data = json.loads(GOOD)
    data["type_defaut"] = "bizarre"
    with pytest.raises(ValidationError):
        RequirementCheck(**data)


def test_chargement_des_exigences():
    assert len(load_requirements()) == 30
    assert len(load_requirements(fonction="aeb")) == 10
