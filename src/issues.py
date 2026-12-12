"""Étape 4 : regrouper les anomalies qui décrivent le même problème, puis résumer chaque groupe.

Méthode :
1. Embeddings : chaque anomalie (titre + description) devient un vecteur.
2. Regroupement hiérarchique « average linkage » :
   - au départ, chaque anomalie est seule dans son groupe ;
   - on fusionne les deux groupes les plus proches (similarité MOYENNE entre leurs anomalies) ;
   - on recommence tant que cette similarité est >= au seuil.
   La moyenne évite l'« effet chaîne » : avec le maximum, une seule paire proche
   suffirait à fusionner deux groupes très différents.
3. LLM : pour chaque groupe de 2 anomalies ou plus, une phrase de résumé.
   (Un groupe d'une seule anomalie garde simplement son titre : pas d'appel inutile.)

Lancement :  python -m src.issues
"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from src.embeddings import cosine_matrix

# Modèle plus gros que pour l'étape 3 : il sépare mieux les anomalies (voir README).
ISSUES_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
THRESHOLD = 0.55


class GroupSummary(BaseModel):
    resume: str = Field(min_length=1)


SYSTEM_PROMPT = """Tu es un ingénieur ADAS qui trie les anomalies remontées par les essais.
On te donne plusieurs anomalies qui décrivent probablement le même problème.
Résume le problème commun en UNE phrase courte, en commençant par la fonction concernée (AEB, ACC ou LKA) si elle est claire.
Réponds UNIQUEMENT avec un objet JSON : {"resume": "..."}"""


def load_issues(path: str = "data/issues.csv") -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def cluster(sim: np.ndarray, threshold: float = THRESHOLD) -> list[list[int]]:
    """Regroupement hiérarchique (average linkage). Renvoie des listes d'indices."""
    groups = [[i] for i in range(len(sim))]
    while len(groups) > 1:
        # Cherche les deux groupes dont la similarité moyenne est la plus forte.
        best_score, best_pair = -1.0, None
        for a, b in combinations(range(len(groups)), 2):
            score = float(np.mean([sim[i, j] for i in groups[a] for j in groups[b]]))
            if score > best_score:
                best_score, best_pair = score, (a, b)
        if best_score < threshold:
            break  # plus aucun groupe assez proche : on s'arrête
        a, b = best_pair
        groups[a] += groups.pop(b)  # b > a, donc l'indice a reste valable
    return groups


def summarize_group(issues: list[dict], llm, max_attempts: int = 2) -> str:
    user = "\n".join(f"- {i['id']} | {i['titre']} : {i['description']}" for i in issues)
    for _ in range(max_attempts):
        try:
            return GroupSummary.model_validate_json(llm.complete(SYSTEM_PROMPT, user, json_mode=True)).resume
        except ValidationError:
            continue
    return "(résumé indisponible)"


def group_issues(llm, embedder, threshold: float = THRESHOLD) -> list[dict]:
    """Renvoie les groupes d'anomalies, du plus grand au plus petit, avec leur résumé."""
    issues = load_issues()
    sim = cosine_matrix(embedder.embed([f"{i['titre']}. {i['description']}" for i in issues]))
    result = []
    for indices in cluster(sim, threshold):
        members = [issues[i] for i in sorted(indices)]
        resume = summarize_group(members, llm) if len(members) > 1 else members[0]["titre"]
        result.append({"anomalies": [m["id"] for m in members], "taille": len(members), "resume": resume})
    result.sort(key=lambda g: g["taille"], reverse=True)
    return result


def main():
    parser = argparse.ArgumentParser(description="Regroupe et résume les anomalies.")
    parser.add_argument("--seuil", type=float, default=THRESHOLD)
    parser.add_argument("--sortie", default="results/issue_groups.json")
    args = parser.parse_args()

    from src.embeddings import Embedder
    from src.llm import GroqLLM

    groups = group_issues(GroqLLM(), Embedder(ISSUES_MODEL), args.seuil)
    for n, g in enumerate(groups, 1):
        print(f"Groupe {n} ({g['taille']}) {', '.join(g['anomalies'])}\n    -> {g['resume']}")
    Path(args.sortie).parent.mkdir(exist_ok=True)
    Path(args.sortie).write_text(json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{len(groups)} groupes -> {args.sortie}")


if __name__ == "__main__":
    main()
