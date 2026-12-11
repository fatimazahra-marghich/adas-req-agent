"""Étape 3 : trouver les exigences qui se contredisent.

Méthode en 2 temps :
1. Embeddings : dans chaque fonction (AEB, ACC, LKA), on calcule la similarité
   de toutes les paires d'exigences et on garde les `top_k` paires les plus proches.
   Deux exigences qui parlent du même sujet (vitesse, distance...) sont plus
   susceptibles de se contredire.
2. LLM : pour chaque paire gardée, le LLM juge s'il y a vraiment contradiction.

Pourquoi ne pas tout donner au LLM ? Avec 10 exigences, il y a 45 paires par fonction ;
avec 1 000 exigences, il y en aurait ~500 000. Le filtre par embeddings limite les appels.

Lancement :  python -m src.conflicts            (toutes les fonctions)
             python -m src.conflicts --fonction AEB
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from src.check_requirements import load_requirements
from src.embeddings import cosine_matrix

TOP_K = 10  # paires gardées par fonction (sur 45 possibles avec 10 exigences)


class ConflictJudgement(BaseModel):
    contradiction: bool
    explication: str = Field(min_length=1)


SYSTEM_PROMPT = """Tu es un ingénieur qualité spécialisé dans les exigences des systèmes ADAS.
On te donne DEUX exigences de la même fonction. Dis si elles se contredisent.

Il y a contradiction si un même système ne peut pas respecter les deux exigences en même temps :
par exemple deux valeurs différentes pour le même seuil, ou une exigence qui interdit ce que l'autre impose.
Il n'y a PAS contradiction si les exigences parlent de sujets différents, se complètent,
ou si l'une est simplement plus précise que l'autre.

Réponds UNIQUEMENT avec un objet JSON : {"contradiction": true ou false, "explication": une phrase courte}

Exemples :
A : « Les feux de route doivent s'éteindre si un véhicule en sens inverse est à moins de 400 m. »
B : « Les feux de route doivent rester allumés tant qu'aucun véhicule n'est à moins de 200 m. »
{"contradiction": true, "explication": "Entre 200 et 400 m, A impose d'éteindre les feux et B de les laisser allumés."}

A : « L'alerte d'angle mort doit allumer un voyant dans le rétroviseur. »
B : « L'alerte d'angle mort doit émettre un son si le clignotant est activé. »
{"contradiction": false, "explication": "Les deux exigences décrivent deux alertes complémentaires."}"""


def candidate_pairs(reqs: list[dict], embedder, top_k: int = TOP_K) -> list[dict]:
    """Renvoie les paires les plus similaires de chaque fonction (avec leur score)."""
    pairs = []
    for fonction in sorted({r["fonction"] for r in reqs}):
        group = [r for r in reqs if r["fonction"] == fonction]
        sim = cosine_matrix(embedder.embed([r["texte"] for r in group]))
        scored = [
            {"a": group[i], "b": group[j], "similarite": round(float(sim[i, j]), 3)}
            for i, j in combinations(range(len(group)), 2)
        ]
        scored.sort(key=lambda p: p["similarite"], reverse=True)
        pairs.extend(scored[:top_k])
    return pairs


def judge_pair(a: dict, b: dict, llm, max_attempts: int = 2) -> ConflictJudgement:
    """Demande au LLM si deux exigences se contredisent (JSON validé par Pydantic)."""
    user = f"A ({a['id']}) : « {a['texte']} »\nB ({b['id']}) : « {b['texte']} »"
    last_error = None
    for _ in range(max_attempts):
        raw = llm.complete(SYSTEM_PROMPT, user, json_mode=True)
        try:
            return ConflictJudgement.model_validate_json(raw)
        except ValidationError as error:
            last_error = error
            user += f"\n\nTa réponse précédente était invalide : {error}. Renvoie un JSON corrigé."
    raise ValueError(f"{a['id']}/{b['id']} : JSON invalide ({last_error})")


def find_conflicts(llm, embedder, fonction: str | None = None, top_k: int = TOP_K, verbose: bool = False) -> list[dict]:
    """Renvoie la liste des contradictions trouvées."""
    conflicts = []
    for pair in candidate_pairs(load_requirements(fonction=fonction), embedder, top_k):
        a, b = pair["a"], pair["b"]
        try:
            judgement = judge_pair(a, b, llm)
        except Exception as error:
            print(f"{a['id']}/{b['id']} ERREUR {error}")
            continue
        if verbose:
            print(f"{a['id']}/{b['id']} sim={pair['similarite']:.3f} contradiction={judgement.contradiction}")
        if judgement.contradiction:
            conflicts.append({
                "exigence_a": a["id"], "exigence_b": b["id"],
                "similarite": pair["similarite"], "explication": judgement.explication,
            })
    return conflicts


def main():
    parser = argparse.ArgumentParser(description="Cherche les contradictions entre exigences.")
    parser.add_argument("--fonction", help="AEB, ACC ou LKA (par défaut : toutes)")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--sortie", default="results/conflicts.json")
    args = parser.parse_args()

    from src.embeddings import Embedder
    from src.llm import GroqLLM

    conflicts = find_conflicts(GroqLLM(), Embedder(), args.fonction, args.top_k, verbose=True)
    print("\nContradictions trouvées :")
    for c in conflicts:
        print(f"- {c['exigence_a']} / {c['exigence_b']} : {c['explication']}")
    Path(args.sortie).parent.mkdir(exist_ok=True)
    Path(args.sortie).write_text(json.dumps(conflicts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{len(conflicts)} contradiction(s) -> {args.sortie}")


if __name__ == "__main__":
    main()
