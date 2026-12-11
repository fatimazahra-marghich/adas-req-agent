"""Embeddings : transformer un texte en vecteur de nombres.

Deux textes qui ont un sens proche donnent des vecteurs proches.
On mesure cette proximité avec la similarité cosinus (de -1 à 1 ; 1 = même sens).
Utilisé à l'étape 3 (contradictions) et à l'étape 4 (anomalies).
"""
import os

import numpy as np

# Masque des avertissements sans gravité de Hugging Face sous Windows.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

CACHE_DIR = ".cache/fastembed"  # modèle gardé dans le projet (ignoré par Git)
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # comprend le français, tourne sur CPU


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME):
        from fastembed import TextEmbedding  # import ici : les tests utilisent un faux Embedder

        self.model = TextEmbedding(model_name, cache_dir=CACHE_DIR)  # téléchargé une seule fois (~220 Mo)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Renvoie une matrice : une ligne (un vecteur) par texte."""
        return np.array(list(self.model.embed(texts)))


def cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    """Similarité cosinus entre toutes les paires de vecteurs."""
    normed = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return normed @ normed.T
