"""Étape 5 : un agent avec outils (tool calling).

Idée : on ne code pas à l'avance « fais A puis B ». On donne au LLM une liste
d'outils (nom + description + paramètres). À chaque étape, le LLM choisit :
- soit d'appeler un ou plusieurs outils -> on exécute le code Python et on lui renvoie le résultat ;
- soit de répondre -> c'est la réponse finale.
La boucle est limitée à MAX_STEPS étapes pour éviter qu'elle tourne sans fin.

Lancement :  python -m src.agent "Analyse les exigences AEB et résume les anomalies"
"""
import json
import sys

from src.check_requirements import check_requirement, load_requirements
from src.conflicts import find_conflicts
from src.issues import ISSUES_MODEL, group_issues

MAX_STEPS = 5

SYSTEM_PROMPT = """Tu es un assistant pour ingénieurs ADAS (fonctions AEB, ACC, LKA).
Tu aides à vérifier des exigences et à trier des anomalies.
Vocabulaire important :
- un « défaut » est un problème dans le TEXTE d'une exigence -> outils check_requirement et find_conflicts ;
- une « anomalie » (ou « issue », « bug ») est un problème constaté sur le véhicule pendant les essais -> outil group_issues.
Utilise les outils pour obtenir les informations : n'invente jamais un résultat.
Si une partie de la demande n'a pas été obtenue avec un outil, appelle l'outil correspondant avant de répondre.
Quand tu as assez d'informations, réponds en français, de façon courte et structurée :
- exigences avec défaut : id, texte original, type de défaut, proposition de reformulation ;
- contradictions : paire d'exigences, texte original des deux exigences, explication ;
- anomalies : groupes et résumé.

Texte original et proposition :
- le « texte original » est l'exigence telle qu'elle est écrite dans les données : recopie-le exactement ;
- la « proposition » est une reformulation inventée par un outil : présente-la toujours comme une proposition ;
- pour expliquer une contradiction, utilise UNIQUEMENT les textes originaux, jamais une proposition.
Ne parle que de ce que l'utilisateur a demandé."""

# Description des outils au format attendu par l'API (format « OpenAI », aussi utilisé par Groq).
FONCTION_PARAM = {"type": "string", "enum": ["AEB", "ACC", "LKA"], "description": "Fonction ADAS à analyser"}
TOOLS = [
    {"type": "function", "function": {
        "name": "check_requirement",
        "description": "Vérifie la qualité des exigences (floue, non testable, incomplète) et propose une reformulation. "
                       "Donne soit un identifiant d'exigence, soit une fonction entière.",
        "parameters": {"type": "object", "properties": {
            "requirement_id": {"type": "string", "description": "Identifiant, par exemple AEB-03"},
            "fonction": FONCTION_PARAM,
        }},
    }},
    {"type": "function", "function": {
        "name": "find_conflicts",
        "description": "Cherche les paires d'exigences qui se contredisent dans une fonction (ou toutes si aucune n'est donnée).",
        "parameters": {"type": "object", "properties": {"fonction": FONCTION_PARAM}},
    }},
    {"type": "function", "function": {
        "name": "group_issues",
        "description": "Regroupe les anomalies (rapports de bugs constatés pendant les essais du véhicule, "
                       "toutes fonctions) qui décrivent le même problème, et résume chaque groupe. "
                       "À utiliser dès que la demande parle d'anomalies, d'issues ou de bugs.",
        "parameters": {"type": "object", "properties": {}},
    }},
]


class Agent:
    def __init__(self, llm, embedder_factory=None, max_steps: int = MAX_STEPS):
        self.llm = llm  # doit avoir les méthodes complete() et chat()
        self.max_steps = max_steps
        self.embedder_factory = embedder_factory  # crée un Embedder seulement si un outil en a besoin
        self._embedders = {}
        self.trace = []  # journal des outils appelés (pour afficher et pour tester)

    # ---------- Les outils : de simples fonctions Python ----------

    def _embedder(self, model_name=None):
        if model_name not in self._embedders:
            self._embedders[model_name] = self.embedder_factory(model_name)
        return self._embedders[model_name]

    def check_requirement(self, requirement_id: str | None = None, fonction: str | None = None) -> dict:
        reqs = load_requirements(fonction=fonction)
        if requirement_id:
            reqs = [r for r in reqs if r["id"] == requirement_id.upper()]
        if not reqs:
            return {"erreur": "aucune exigence trouvée"}
        defauts, nb_ok = [], 0
        for r in reqs:
            c = check_requirement(r["id"], r["texte"], self.llm)
            if c.statut == "ok":
                nb_ok += 1
            else:  # on ne renvoie que l'utile : moins de texte = moins de tokens
                defauts.append({"id": c.id, "texte_original": r["texte"], "type": c.type_defaut,
                                "explication": c.explication, "proposition_reformulation": c.reformulation})
        return {"nb_verifiees": len(reqs), "nb_ok": nb_ok, "defauts": defauts}

    def find_conflicts(self, fonction: str | None = None) -> dict:
        conflicts = find_conflicts(self.llm, self._embedder(), fonction)
        # On ajoute le texte original des deux exigences : le LLM s'appuie dessus, pas sur une reformulation.
        textes = {r["id"]: r["texte"] for r in load_requirements()}
        for c in conflicts:
            c["texte_original_a"] = textes[c["exigence_a"]]
            c["texte_original_b"] = textes[c["exigence_b"]]
        return {"contradictions": conflicts}

    def group_issues(self) -> dict:
        return {"groupes": group_issues(self.llm, self._embedder(ISSUES_MODEL))}

    def run_tool(self, name: str, arguments: str) -> dict:
        """Exécute l'outil demandé par le LLM. Une erreur est renvoyée au LLM au lieu de tout arrêter."""
        tools = {"check_requirement": self.check_requirement,
                 "find_conflicts": self.find_conflicts,
                 "group_issues": self.group_issues}
        if name not in tools:
            return {"erreur": f"outil inconnu : {name}"}
        try:
            args = json.loads(arguments or "{}")
            return tools[name](**args)
        except Exception as error:
            return {"erreur": f"{type(error).__name__} : {error}"}

    # ---------- La boucle de l'agent ----------

    def run(self, question: str) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": question}]
        for step in range(1, self.max_steps + 1):
            reply = self.llm.chat(messages, tools=TOOLS)
            if not reply["tool_calls"]:
                return reply["content"] or ""  # pas d'outil demandé : c'est la réponse finale

            # On garde dans l'historique la demande d'outils du LLM...
            messages.append({"role": "assistant", "content": reply["content"] or "", "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in reply["tool_calls"]]})
            # ... puis le résultat de chaque outil.
            for call in reply["tool_calls"]:
                print(f"[étape {step}] outil {call['name']}({call['arguments']})", flush=True)
                result = self.run_tool(call["name"], call["arguments"])
                self.trace.append({"etape": step, "outil": call["name"], "arguments": call["arguments"]})
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(result, ensure_ascii=False)})

        # Nombre maximum d'étapes atteint : on demande une réponse finale, sans outils.
        messages.append({"role": "user", "content": "Nombre maximum d'étapes atteint. Réponds maintenant avec ce que tu sais."})
        return self.llm.chat(messages)["content"] or ""


def main():
    question = " ".join(sys.argv[1:]) or "Analyse les exigences AEB et résume les anomalies."
    from src.embeddings import Embedder
    from src.llm import GroqLLM

    agent = Agent(GroqLLM(), embedder_factory=lambda name: Embedder(name) if name else Embedder())
    print(f"Question : {question}\n")
    answer = agent.run(question)
    print("\n" + "=" * 60 + "\n" + answer)


if __name__ == "__main__":
    main()
