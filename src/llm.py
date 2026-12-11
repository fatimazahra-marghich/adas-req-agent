"""Connexion au LLM (API Groq).

Tout le projet passe par la classe GroqLLM. Dans les tests, on la remplace
par un faux LLM qui a la même méthode `complete` : les tests marchent sans clé API.
"""
import os

from dotenv import load_dotenv
from groq import Groq

DEFAULT_MODEL = "openai/gpt-oss-120b"


class GroqLLM:
    def __init__(self, model: str | None = None):
        # Lit le fichier .env du dossier où l'on lance le programme.
        load_dotenv(os.path.join(os.getcwd(), ".env"))
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY manquante : crée le fichier .env (voir .env.example).")
        self.client = Groq()  # lit GROQ_API_KEY tout seul
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_MODEL)

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        """Envoie un message système + un message utilisateur, renvoie le texte de la réponse."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0,  # réponses les plus stables possible (utile pour évaluer)
            max_tokens=2000,  # assez de place : ce modèle "réfléchit" avant de répondre
            # json_object oblige le modèle à renvoyer un JSON valide
            response_format={"type": "json_object"} if json_mode else None,
        )
        return response.choices[0].message.content or ""
