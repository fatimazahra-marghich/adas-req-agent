"""Tests de l'étape 5 : la boucle de l'agent avec un LLM simulé.

Le faux LLM « joue » un scénario : d'abord il demande un outil, puis il répond.
Les outils sont remplacés par de petites fonctions : aucun appel réseau.
"""
import json

from src.agent import Agent


class ScriptedLLM:
    """Renvoie, dans l'ordre, les réponses de chat() prévues dans le scénario."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen_messages = []

    def chat(self, messages, tools=None):
        self.seen_messages.append(list(messages))
        return self.replies.pop(0)

    def complete(self, system, user, json_mode=False):
        raise AssertionError("ne doit pas être appelé dans ces tests")


def tool_call(name, args, call_id="c1"):
    return {"content": None, "tool_calls": [{"id": call_id, "name": name, "arguments": json.dumps(args)}]}


def answer(text):
    return {"content": text, "tool_calls": []}


def make_agent(replies, max_steps=5):
    agent = Agent(ScriptedLLM(replies), max_steps=max_steps)
    agent.find_conflicts = lambda fonction=None: {"contradictions": [{"exigence_a": "AEB-01", "exigence_b": "AEB-08"}]}
    agent.group_issues = lambda: {"groupes": [{"anomalies": ["ISS-01", "ISS-05"], "resume": "freinage fantôme"}]}
    return agent


def test_reponse_directe_sans_outil():
    agent = make_agent([answer("Bonjour")])
    assert agent.run("Salut") == "Bonjour"
    assert agent.trace == []


def test_un_outil_puis_reponse():
    agent = make_agent([tool_call("find_conflicts", {"fonction": "AEB"}), answer("1 contradiction")])
    assert agent.run("Contradictions AEB ?") == "1 contradiction"
    assert agent.trace[0]["outil"] == "find_conflicts"
    # Le résultat de l'outil a bien été renvoyé au LLM :
    last_messages = agent.llm.seen_messages[-1]
    assert last_messages[-1]["role"] == "tool"
    assert "AEB-08" in last_messages[-1]["content"]


def test_outil_inconnu_ne_plante_pas():
    agent = make_agent([tool_call("supprimer_tout", {}), answer("ok")])
    assert agent.run("?") == "ok"
    assert "outil inconnu" in agent.llm.seen_messages[-1][-1]["content"]


def test_mauvais_arguments_ne_plantent_pas():
    agent = make_agent([tool_call("group_issues", {"parametre_bizarre": 1}), answer("ok")])
    assert agent.run("?") == "ok"
    assert "erreur" in agent.llm.seen_messages[-1][-1]["content"]


def test_check_requirement_renvoie_texte_original_et_proposition():
    class CheckLLM:
        def complete(self, system, user, json_mode=False):
            return json.dumps({"id": "AEB-09", "statut": "defaut", "type_defaut": "incomplete",
                               "explication": "condition manquante",
                               "reformulation": "PROPOSITION INVENTEE", "cas_de_test": ["test"]})

    result = Agent(CheckLLM()).check_requirement(requirement_id="AEB-09")
    defaut = result["defauts"][0]
    assert defaut["texte_original"] == "Le système AEB doit se désactiver automatiquement."
    assert defaut["proposition_reformulation"] == "PROPOSITION INVENTEE"


def test_boucle_limitee():
    # Le LLM demande des outils sans jamais s'arrêter : l'agent coupe après max_steps.
    replies = [tool_call("group_issues", {}, f"c{i}") for i in range(3)] + [answer("réponse forcée")]
    agent = make_agent(replies, max_steps=3)
    assert agent.run("?") == "réponse forcée"
    assert len(agent.trace) == 3
