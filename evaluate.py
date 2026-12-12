"""Étape 6 : évaluer l'agent en comparant ses résultats à la vérité terrain.

Trois évaluations :
A. Défauts individuels (check_requirement) : floue, non testable, incomplète.
   Les 3 exigences « contradictoires » sont exclues ici : on ne peut pas voir une
   contradiction en lisant UNE exigence seule. Elles sont évaluées en B.
B. Contradictions (find_conflicts) : on compare des PAIRES d'exigences.
C. Groupes d'anomalies (group_issues) : on compare des PAIRES d'anomalies
   (« ces deux anomalies sont-elles dans le même groupe ? »).

Rappel des mesures :
- précision = parmi ce que l'agent a signalé, la part qui est juste ;
- rappel    = parmi ce qu'il fallait trouver, la part que l'agent a trouvée ;
- F1        = moyenne (harmonique) des deux.

Lancement :  python evaluate.py            (1 passage)
             python evaluate.py --runs 3   (3 passages : le LLM ne répond pas toujours pareil)
"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

LABELS_REQ = "data/requirements_labels.csv"
LABELS_ISS = "data/issues_labels.csv"
INDIVIDUAL_TYPES = {"floue", "non_testable", "incomplete"}


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ---------- Mesures (fonctions pures, testées dans tests/test_evaluate.py) ----------


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    rappel = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 2), "rappel": round(rappel, 2), "f1": round(f1, 2)}


def eval_defects(checks: dict, labels: list[dict]) -> dict:
    """checks : {id: {"statut", "type_defaut"}} renvoyé par le LLM."""
    tp = fp = fn = bon_type = 0
    erreurs = []
    evaluees = [l for l in labels if l["type_defaut"] != "contradictoire"]
    for label in evaluees:
        pred = checks.get(label["id"], {"statut": "erreur", "type_defaut": "?"})
        vrai_defaut = label["statut"] == "defaut"
        predit_defaut = pred["statut"] == "defaut"
        if vrai_defaut and predit_defaut:
            tp += 1
            if pred["type_defaut"] == label["type_defaut"]:
                bon_type += 1
            else:
                erreurs.append(f"{label['id']} : défaut bien vu, mais type « {pred['type_defaut']} » au lieu de « {label['type_defaut']} »")
        elif predit_defaut:
            fp += 1
            erreurs.append(f"{label['id']} : fausse alerte (« {pred['type_defaut']} ») alors que l'exigence est ok")
        elif vrai_defaut:
            fn += 1
            erreurs.append(f"{label['id']} : défaut « {label['type_defaut']} » non détecté")
    result = prf(tp, fp, fn)
    result["nb_exigences"] = len(evaluees)
    result["type_correct"] = f"{bon_type}/{tp}"
    result["erreurs"] = erreurs
    return result


def eval_conflicts(predicted: list[tuple], labels: list[dict]) -> dict:
    truth = {frozenset((l["id"], l["conflit_avec"])) for l in labels if l["conflit_avec"]}
    pred = {frozenset(p) for p in predicted}
    result = prf(len(pred & truth), len(pred - truth), len(truth - pred))
    result["erreurs"] = ([f"{' / '.join(sorted(p))} : fausse contradiction" for p in pred - truth]
                         + [f"{' / '.join(sorted(p))} : contradiction manquée" for p in truth - pred])
    return result


def eval_groups(predicted: list[list[str]], truth: dict) -> dict:
    """predicted : liste de groupes d'ids ; truth : {id: groupe attendu}."""
    pred_group = {i: n for n, group in enumerate(predicted) for i in group}
    tp = fp = fn = 0
    erreurs = []
    for a, b in combinations(sorted(truth), 2):
        same_pred, same_true = pred_group[a] == pred_group[b], truth[a] == truth[b]
        if same_pred and same_true:
            tp += 1
        elif same_pred:
            fp += 1
            erreurs.append(f"{a} et {b} regroupées à tort ({truth[a]} ≠ {truth[b]})")
        elif same_true:
            fn += 1
            erreurs.append(f"{a} et {b} séparées à tort (même groupe {truth[a]})")
    # Un groupe attendu est « parfait » si l'agent l'a trouvé exactement, sans rien en plus.
    attendus = {}
    for i, g in truth.items():
        attendus.setdefault(g, set()).add(i)
    trouves = [set(g) for g in predicted]
    parfaits = sum(1 for g in attendus.values() if g in trouves)
    result = prf(tp, fp, fn)
    result["groupes_parfaits"] = f"{parfaits}/{len(attendus)}"
    result["erreurs"] = erreurs
    return result


# ---------- Lancement réel (avec le LLM) ----------


def run_once(llm, embedders) -> dict:
    from src.check_requirements import check_requirement, load_requirements
    from src.conflicts import find_conflicts
    from src.issues import group_issues

    labels = read_csv(LABELS_REQ)
    checks = {}
    for req in load_requirements():
        try:
            checks[req["id"]] = check_requirement(req["id"], req["texte"], llm).model_dump()
        except Exception as error:
            print(f"  {req['id']} : erreur ({error})")
    conflicts = find_conflicts(llm, embedders["petit"])
    groups = group_issues(llm, embedders["mpnet"])
    truth_groups = {r["id"]: r["groupe"] for r in read_csv(LABELS_ISS)}
    return {
        "A_defauts": eval_defects(checks, labels),
        "B_contradictions": eval_conflicts([(c["exigence_a"], c["exigence_b"]) for c in conflicts], labels),
        "C_anomalies": eval_groups([g["anomalies"] for g in groups], truth_groups),
    }


def print_report(runs: list[dict]) -> str:
    lines = []
    names = {"A_defauts": "A. Défauts individuels (27 exigences)",
             "B_contradictions": "B. Contradictions (paires)",
             "C_anomalies": "C. Groupes d'anomalies (paires)"}
    lines.append("| Évaluation | Passage | Précision | Rappel | F1 | Détail |")
    lines.append("|---|---|---|---|---|---|")
    for key, name in names.items():
        for n, run in enumerate(runs, 1):
            r = run[key]
            detail = f"type correct {r['type_correct']}" if key == "A_defauts" else (
                f"groupes parfaits {r['groupes_parfaits']}" if key == "C_anomalies" else f"TP={r['tp']} FP={r['fp']} FN={r['fn']}")
            lines.append(f"| {name} | {n} | {r['precision']:.2f} | {r['rappel']:.2f} | {r['f1']:.2f} | {detail} |")
    for n, run in enumerate(runs, 1):
        lines.append(f"\nErreurs du passage {n} :")
        for key, name in names.items():
            for e in run[key]["erreurs"]:
                lines.append(f"- [{name.split('.')[0]}] {e}")
    report = "\n".join(lines)
    print(report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Évalue l'agent par rapport à la vérité terrain.")
    parser.add_argument("--runs", type=int, default=1)
    args = parser.parse_args()

    from src.embeddings import Embedder
    from src.issues import ISSUES_MODEL
    from src.llm import GroqLLM

    llm = GroqLLM()
    embedders = {"petit": Embedder(), "mpnet": Embedder(ISSUES_MODEL)}
    runs = []
    for n in range(1, args.runs + 1):
        print(f"Passage {n}/{args.runs}...", flush=True)
        runs.append(run_once(llm, embedders))

    Path("results").mkdir(exist_ok=True)
    report = print_report(runs)
    Path("results/evaluation.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
    Path("results/evaluation.md").write_text(f"Modèle LLM : {llm.model}\n\n{report}\n", encoding="utf-8")
    print("\n-> results/evaluation.json et results/evaluation.md")


if __name__ == "__main__":
    main()
