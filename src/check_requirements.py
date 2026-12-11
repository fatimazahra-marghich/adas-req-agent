"""Étape 2 : vérifier chaque exigence avec le LLM.

Pour chaque exigence, le LLM renvoie un JSON que l'on valide avec Pydantic :
statut, type de défaut, explication, reformulation et 1 à 2 cas de test.

Remarque : ici on regarde UNE exigence à la fois. Une contradiction concerne
DEUX exigences : elle sera cherchée à l'étape 3 (src/conflicts.py).

Lancement :  python -m src.check_requirements            (toutes les exigences)
             python -m src.check_requirements --fonction AEB
"""
import argparse
import csv
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

# ---------- 1. Le format de réponse attendu (validé par Pydantic) ----------


class RequirementCheck(BaseModel):
    id: str
    statut: Literal["ok", "defaut"]
    type_defaut: Literal["aucun", "floue", "non_testable", "incomplete"]
    explication: str = Field(min_length=1)
    reformulation: str = Field(min_length=1)
    cas_de_test: list[str] = Field(min_length=1, max_length=2)


# ---------- 2. Le prompt : rôle + critères + exemples (few-shot) ----------
# Les exemples parlent d'AUTRES fonctions (feux de route, angle mort) que nos
# données : sinon le LLM verrait déjà les réponses et l'évaluation serait faussée.

SYSTEM_PROMPT = """Tu es un ingénieur qualité spécialisé dans les exigences des systèmes ADAS (aides à la conduite).
Tu vérifies UNE exigence à la fois.

Une bonne exigence est :
- claire : un seul sens possible, aucun mot vague ;
- mesurable : chaque grandeur a une valeur et une unité (s, m, km/h, m/s², Nm, %) ;
- testable : on peut écrire un test avec un résultat réussi / échoué ;
- complète : elle dit QUAND (condition), QUOI (action) et COMBIEN (valeur).

Types de défaut possibles (choisis le principal) :
- "floue" : contient un mot vague comme « rapidement », « suffisant », « assez », « tôt », « confortable » ;
- "non_testable" : une propriété sans aucune valeur ni unité, impossible à vérifier par un test ;
- "incomplete" : l'action est précise mais la condition de déclenchement (quand ? dans quelle situation ?) manque ;
- "aucun" : l'exigence est bonne (statut "ok").

Réponds UNIQUEMENT avec un objet JSON, avec exactement ces clés :
{"id": str, "statut": "ok" ou "defaut", "type_defaut": "aucun" | "floue" | "non_testable" | "incomplete",
 "explication": une phrase courte, "reformulation": exigence claire, mesurable et testable (reprends le texte si statut "ok"),
 "cas_de_test": liste de 1 ou 2 cas de test courts}
Dans une reformulation, si tu dois inventer une valeur, choisis une valeur réaliste."""

FEW_SHOT = """Exemples :

Exigence X-1 : « Le système de feux de route automatiques doit passer en feux de croisement lorsqu'un véhicule venant en sens inverse est détecté à moins de 400 m, en moins de 0,5 s. »
{"id": "X-1", "statut": "ok", "type_defaut": "aucun", "explication": "Condition, distance et délai sont précis et mesurables.", "reformulation": "Le système de feux de route automatiques doit passer en feux de croisement lorsqu'un véhicule venant en sens inverse est détecté à moins de 400 m, en moins de 0,5 s.", "cas_de_test": ["Véhicule en sens inverse à 350 m : vérifier le passage en feux de croisement en moins de 0,5 s."]}

Exigence X-2 : « Le système d'alerte d'angle mort doit prévenir le conducteur suffisamment tôt. »
{"id": "X-2", "statut": "defaut", "type_defaut": "floue", "explication": "« suffisamment tôt » n'a pas de valeur mesurable.", "reformulation": "Le système d'alerte d'angle mort doit allumer le voyant du rétroviseur en moins de 300 ms lorsqu'un véhicule entre dans la zone d'angle mort (jusqu'à 3 m derrière le rétroviseur).", "cas_de_test": ["Un véhicule entre dans l'angle mort : mesurer un délai d'allumage du voyant inférieur à 300 ms.", "Aucun véhicule dans l'angle mort : vérifier que le voyant reste éteint."]}

Exigence X-3 : « Le système d'alerte d'angle mort doit émettre un signal sonore de 70 dB. »
{"id": "X-3", "statut": "defaut", "type_defaut": "incomplete", "explication": "La valeur est précise mais on ne sait pas dans quelle situation le signal doit être émis.", "reformulation": "Le système d'alerte d'angle mort doit émettre un signal sonore de 70 dB lorsque le conducteur active le clignotant alors qu'un véhicule est présent dans l'angle mort de ce côté.", "cas_de_test": ["Clignotant gauche activé avec un véhicule dans l'angle mort gauche : mesurer un signal sonore de 70 dB ± 3 dB."]}
"""


# ---------- 3. Appel au LLM + validation ----------


def check_requirement(req_id: str, text: str, llm, max_attempts: int = 2) -> RequirementCheck:
    """Demande au LLM de vérifier une exigence. Réessaie une fois si le JSON est invalide."""
    user = f"{FEW_SHOT}\nExigence {req_id} : « {text} »"
    last_error = None
    for _ in range(max_attempts):
        raw = llm.complete(SYSTEM_PROMPT, user, json_mode=True)
        try:
            result = RequirementCheck.model_validate_json(raw)
            result.id = req_id  # on garde notre identifiant, même si le LLM l'a mal recopié
            return result
        except ValidationError as error:
            last_error = error
            # On renvoie l'erreur au LLM pour qu'il corrige son JSON.
            user += f"\n\nTa réponse précédente était invalide : {error}. Renvoie un JSON corrigé."
    raise ValueError(f"{req_id} : JSON invalide après {max_attempts} essais ({last_error})")


def load_requirements(path: str = "data/requirements.csv", fonction: str | None = None) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if fonction:
        rows = [r for r in rows if r["fonction"] == fonction.upper()]
    return rows


def main():
    parser = argparse.ArgumentParser(description="Vérifie les exigences ADAS avec le LLM.")
    parser.add_argument("--fonction", help="AEB, ACC ou LKA (par défaut : toutes)")
    parser.add_argument("--sortie", default="results/checks.json")
    args = parser.parse_args()

    from src.llm import GroqLLM  # importé ici pour que les tests n'aient pas besoin de clé

    llm = GroqLLM()
    results = []
    for req in load_requirements(fonction=args.fonction):
        try:
            check = check_requirement(req["id"], req["texte"], llm)
            results.append(check.model_dump())
            print(f"{check.id:7} {check.statut:6} {check.type_defaut:13} {check.explication}")
        except Exception as error:  # une erreur sur une exigence n'arrête pas tout
            print(f"{req['id']:7} ERREUR  {error}")
            results.append({"id": req["id"], "erreur": str(error)})

    Path(args.sortie).parent.mkdir(exist_ok=True)
    Path(args.sortie).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{len(results)} exigences vérifiées -> {args.sortie}")


if __name__ == "__main__":
    main()
