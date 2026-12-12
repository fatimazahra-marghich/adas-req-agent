# adas-req-agent

Un petit **agent IA (LLM)** qui aide un ingénieur à **vérifier des exigences ADAS** et à **trier des anomalies**.

> ⚠️ **Toutes les données sont fictives**, écrites à la main pour apprendre : 30 exigences et 20 anomalies.
> C'est très peu : les résultats ci-dessous montrent le comportement de l'agent, pas une performance fiable.
> Aucune donnée réelle ou confidentielle d'entreprise n'est utilisée.

## Objectif

Quand un projet automobile a des centaines d'exigences et d'anomalies, les relire prend beaucoup de temps.
Ce projet teste une idée simple : un LLM peut-il faire un **premier tri** que l'ingénieur vérifie ensuite ?

L'agent sait :
1. **vérifier une exigence** : est-elle claire, mesurable, testable, complète ? Sinon, il propose une reformulation et des cas de test ;
2. **trouver les contradictions** entre exigences d'une même fonction ;
3. **regrouper les anomalies** qui décrivent le même problème avec des mots différents, et résumer chaque groupe ;
4. **choisir lui-même ses outils** pour répondre à une demande comme « Analyse les exigences AEB et résume les anomalies ».

## Notions utiles

### Les 3 fonctions ADAS du projet
Les **ADAS** (Advanced Driver Assistance Systems) sont les aides à la conduite.

| Fonction | Nom complet | Ce qu'elle fait |
|---|---|---|
| **AEB** | Automatic Emergency Braking | freine automatiquement si une collision est imminente |
| **ACC** | Adaptive Cruise Control | garde une vitesse choisie et ralentit pour garder une distance avec le véhicule devant |
| **LKA** | Lane Keeping Assist | corrige légèrement le volant quand le véhicule sort de sa voie |

### Une bonne exigence
Une **exigence** dit ce qu'un système **doit** faire. Une bonne exigence est :
- **claire** : un seul sens possible, sans mot vague ;
- **mesurable** : chaque grandeur a une valeur et une unité (1,5 s, 6 m/s², 80 km/h) ;
- **testable** : on peut écrire un test qui dit « réussi » ou « échoué » ;
- **complète** : elle dit **quand** (condition), **quoi** (action) et **combien** (valeur) ;
- **cohérente** : elle ne contredit pas une autre exigence.

Les défauts glissés volontairement dans les données :

| Défaut | Exemple (fictif) |
|---|---|
| floue | « Le système AEB doit freiner **rapidement** lorsqu'un piéton apparaît. » |
| non testable | « Le système AEB doit être **fiable** dans toutes les conditions. » |
| incomplète | « Le système LKA doit appliquer un couple de 2 Nm au volant. » (quand ?) |
| contradictoire | AEB-01 : freinage jusqu'à 80 km/h ↔ AEB-08 : jamais de freinage au-dessus de 60 km/h |

### Une anomalie
Une **anomalie** (issue, bug) est un problème constaté pendant les essais du véhicule.
Plusieurs testeurs décrivent souvent **le même problème avec des mots différents** (« freinage sous un pont », « freinage fantôme sous un portique »…) : les regrouper évite de traiter un doublon plusieurs fois.

## Comment ça marche

| Étape | Fichier | Méthode |
|---|---|---|
| Données et vérité terrain | `data/` | 30 exigences (12 avec un défaut), 20 anomalies (9 groupes attendus) |
| Connexion au LLM | `src/llm.py` | API Groq, modèle `openai/gpt-oss-120b`, `temperature=0` |
| Vérifier une exigence | `src/check_requirements.py` | prompt avec rôle + critères + 3 exemples (few-shot) ; JSON validé avec **Pydantic** ; 2ᵉ essai si le JSON est invalide |
| Contradictions | `src/conflicts.py` | **embeddings** → 10 paires les plus proches par fonction (sur 45) → le LLM juge chaque paire |
| Anomalies | `src/issues.py` | embeddings → regroupement hiérarchique *average linkage* (seuil 0,55) → le LLM résume chaque groupe |
| Agent | `src/agent.py` | **tool calling** : 3 outils (`check_requirement`, `find_conflicts`, `group_issues`), boucle limitée à 5 étapes |
| Évaluation | `evaluate.py` | précision, rappel, F1 par rapport à la vérité terrain + liste des erreurs |

Quelques choix expliqués :
- **Few-shot sur d'autres fonctions** : les exemples du prompt parlent de feux de route et d'angle mort, pas d'AEB/ACC/LKA, pour ne pas donner les réponses au LLM.
- **Pydantic** : si le LLM renvoie un statut inconnu ou 3 cas de test au lieu de 1 à 2, la réponse est refusée.
- **Embeddings avant le LLM** : avec 1 000 exigences il y aurait ~500 000 paires ; les embeddings gardent seulement les paires qui parlent du même sujet. Ils tournent sur CPU avec `fastembed` (sans GPU, sans PyTorch).
- **Average linkage** : on fusionne deux groupes si leur similarité *moyenne* dépasse le seuil ; cela évite l'« effet chaîne » où une seule paire proche colle deux groupes différents.
- **Défaut ≠ anomalie dans le prompt de l'agent** : au premier essai, l'agent confondait les deux et inventait une section « anomalies ». Préciser ce vocabulaire dans le prompt a corrigé le problème.
- **Texte original ≠ proposition** : dans un essai, l'agent a expliqué une contradiction avec sa *propre reformulation* d'AEB-09 (« dès que le conducteur freine »), alors que l'exigence originale dit seulement « se désactiver automatiquement ». Les outils renvoient maintenant le texte original, et le prompt impose de le citer et de n'expliquer les contradictions qu'à partir des textes originaux.

## Structure

```
data/                    exigences, anomalies et vérité terrain (fictives)
src/llm.py               appel au LLM (Groq)
src/check_requirements.py
src/embeddings.py        embeddings + similarité cosinus
src/conflicts.py
src/issues.py
src/agent.py
evaluate.py
tests/                   27 tests avec LLM et embeddings simulés (sans clé API)
results/evaluation.md    résultats de l'évaluation
```

## Lancer le projet (Windows, PowerShell)

Il faut Python 3.11+ et une clé API Groq gratuite (https://console.groq.com).

```powershell
git clone https://github.com/fatimazahra-marghich/adas-req-agent.git
cd adas-req-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env      # puis colle ta clé dans .env (ce fichier n'est jamais poussé sur GitHub)
```

```powershell
python -m pytest -q                                   # tests, sans clé API
python -m src.check_requirements --fonction AEB       # vérifier les exigences AEB
python -m src.conflicts                               # chercher les contradictions
python -m src.issues                                  # regrouper les anomalies
python -m src.agent "Analyse les exigences AEB et résume les anomalies."
python evaluate.py --runs 3                           # évaluation (~15 min)
```

Au premier lancement, les modèles d'embeddings (~220 Mo et ~1 Go) sont téléchargés dans `.cache/`.

## Résultats

Obtenus le 12/12/2026 sur mon PC (Windows, sans GPU), modèle `openai/gpt-oss-120b` via Groq, **3 passages**
(le LLM ne répond pas toujours exactement pareil, même avec `temperature=0`). Détail : [results/evaluation.md](results/evaluation.md).

| Évaluation | Précision | Rappel | F1 | Détail |
|---|---|---|---|---|
| A. Défauts individuels (27 exigences*) | 0,60 – 0,64 | 1,00 | 0,75 – 0,78 | type de défaut correct : 8/9, 8/9, 9/9 |
| B. Contradictions (paires) | 0,60 | 1,00 | 0,75 | 3 trouvées sur 3, 2 fausses alertes (identique aux 3 passages) |
| C. Groupes d'anomalies (paires) | 0,58 | 0,88 | 0,70 | 5 groupes parfaits sur 9 (identique aux 3 passages) |

\* Les 3 exigences contradictoires sont évaluées en B : on ne peut pas voir une contradiction en lisant une exigence seule.

Ce que montrent les erreurs :
- **Le LLM est trop sévère** : il trouve tous les défauts, mais signale 5 à 6 exigences correctes par passage, surtout comme « incomplètes » (ACC-03, ACC-10, LKA-03 à chaque passage). Certaines alertes se discutent : ma vérité terrain est aussi un jugement.
- **Fausses contradictions** : AEB-03/AEB-09 (AEB-09, incomplète, est interprétée comme « le système se désactive tout le temps ») et LKA-01/LKA-02.
- **Regroupement** : les embeddings regroupent surtout par *fonction* plutôt que par *cause* : les 3 problèmes ACC (motos non détectées, coupure lente, vitesse non mémorisée) sont fusionnés ; une anomalie « tunnel / luminosité » LKA reste seule.

## Limites

- **Données fictives et très peu nombreuses** (30 exigences, 20 anomalies), écrites par la même personne que la vérité terrain : les chiffres ne se généralisent pas.
- **Paramètres choisis en regardant la vérité terrain** : le nombre de paires gardées (10), le seuil (0,55) et le modèle d'embeddings ont été choisis après avoir regardé ces mêmes données. Les scores B et C sont donc probablement **optimistes**. Il faudrait un jeu de données séparé pour régler ces paramètres.
- **La vérité terrain est un jugement** : « floue » et « non testable » se recouvrent parfois, et une exigence « ok » peut être jugée incomplète par un expert.
- **Résultats non parfaitement reproductibles** : le LLM varie un peu d'un lancement à l'autre.
- **Dépendance à une API externe** (Groq, offre gratuite) : limites de débit, modèles qui peuvent disparaître (cela est arrivé pendant le projet).
- Le LLM peut **inventer des valeurs** dans ses reformulations (ex. « 4 m/s² ») : elles doivent être validées par un ingénieur. C'est pourquoi l'agent les présente comme des « propositions », à côté du texte original.
- La **réponse finale de l'agent** reformule les résultats des outils : elle peut ajouter de petits détails absents des données (ex. « empêchant l'analyse post-événement ») ou interpréter la demande différemment d'un lancement à l'autre (toutes les anomalies, ou seulement celles de l'AEB).

## Pistes d'amélioration

- Faire **vérifier chaque groupe d'anomalies par le LLM** (et le couper si les causes diffèrent).
- Donner au LLM **le contexte des autres exigences** pour réduire les fausses alertes « incomplète ».
- Créer un **jeu de validation séparé** pour régler seuils et paramètres sans biaiser l'évaluation.
- Comparer plusieurs LLM et plusieurs prompts avec `evaluate.py`.
- Lire les exigences depuis un vrai outil (export ReqIF, Jira…) et ajouter une petite interface.
