Modèle LLM : openai/gpt-oss-120b

| Évaluation | Passage | Précision | Rappel | F1 | Détail |
|---|---|---|---|---|---|
| A. Défauts individuels (27 exigences) | 1 | 0.64 | 1.00 | 0.78 | type correct 8/9 |
| A. Défauts individuels (27 exigences) | 2 | 0.64 | 1.00 | 0.78 | type correct 8/9 |
| A. Défauts individuels (27 exigences) | 3 | 0.60 | 1.00 | 0.75 | type correct 9/9 |
| B. Contradictions (paires) | 1 | 0.60 | 1.00 | 0.75 | TP=3 FP=2 FN=0 |
| B. Contradictions (paires) | 2 | 0.60 | 1.00 | 0.75 | TP=3 FP=2 FN=0 |
| B. Contradictions (paires) | 3 | 0.60 | 1.00 | 0.75 | TP=3 FP=2 FN=0 |
| C. Groupes d'anomalies (paires) | 1 | 0.58 | 0.88 | 0.70 | groupes parfaits 5/9 |
| C. Groupes d'anomalies (paires) | 2 | 0.58 | 0.88 | 0.70 | groupes parfaits 5/9 |
| C. Groupes d'anomalies (paires) | 3 | 0.58 | 0.88 | 0.70 | groupes parfaits 5/9 |

Erreurs du passage 1 :
- [A] AEB-03 : défaut bien vu, mais type « non_testable » au lieu de « floue »
- [A] ACC-03 : fausse alerte (« incomplete ») alors que l'exigence est ok
- [A] ACC-10 : fausse alerte (« incomplete ») alors que l'exigence est ok
- [A] LKA-02 : fausse alerte (« non_testable ») alors que l'exigence est ok
- [A] LKA-03 : fausse alerte (« incomplete ») alors que l'exigence est ok
- [A] LKA-05 : fausse alerte (« non_testable ») alors que l'exigence est ok
- [B] LKA-01 / LKA-02 : fausse contradiction
- [B] AEB-03 / AEB-09 : fausse contradiction
- [C] ISS-02 et ISS-06 regroupées à tort (G2 ≠ G5)
- [C] ISS-02 et ISS-12 regroupées à tort (G2 ≠ G5)
- [C] ISS-02 et ISS-19 regroupées à tort (G2 ≠ G8)
- [C] ISS-03 et ISS-15 séparées à tort (même groupe G3)
- [C] ISS-06 et ISS-08 regroupées à tort (G5 ≠ G2)
- [C] ISS-06 et ISS-14 regroupées à tort (G5 ≠ G2)
- [C] ISS-06 et ISS-19 regroupées à tort (G5 ≠ G8)
- [C] ISS-08 et ISS-12 regroupées à tort (G2 ≠ G5)
- [C] ISS-08 et ISS-19 regroupées à tort (G2 ≠ G8)
- [C] ISS-09 et ISS-15 séparées à tort (même groupe G3)
- [C] ISS-12 et ISS-14 regroupées à tort (G5 ≠ G2)
- [C] ISS-12 et ISS-19 regroupées à tort (G5 ≠ G8)
- [C] ISS-14 et ISS-19 regroupées à tort (G2 ≠ G8)

Erreurs du passage 2 :
- [A] AEB-02 : fausse alerte (« incomplete ») alors que l'exigence est ok
- [A] AEB-03 : défaut bien vu, mais type « non_testable » au lieu de « floue »
- [A] ACC-03 : fausse alerte (« incomplete ») alors que l'exigence est ok
- [A] ACC-10 : fausse alerte (« incomplete ») alors que l'exigence est ok
- [A] LKA-02 : fausse alerte (« non_testable ») alors que l'exigence est ok
- [A] LKA-03 : fausse alerte (« incomplete ») alors que l'exigence est ok
- [B] LKA-01 / LKA-02 : fausse contradiction
- [B] AEB-03 / AEB-09 : fausse contradiction
- [C] ISS-02 et ISS-06 regroupées à tort (G2 ≠ G5)
- [C] ISS-02 et ISS-12 regroupées à tort (G2 ≠ G5)
- [C] ISS-02 et ISS-19 regroupées à tort (G2 ≠ G8)
- [C] ISS-03 et ISS-15 séparées à tort (même groupe G3)
- [C] ISS-06 et ISS-08 regroupées à tort (G5 ≠ G2)
- [C] ISS-06 et ISS-14 regroupées à tort (G5 ≠ G2)
- [C] ISS-06 et ISS-19 regroupées à tort (G5 ≠ G8)
- [C] ISS-08 et ISS-12 regroupées à tort (G2 ≠ G5)
- [C] ISS-08 et ISS-19 regroupées à tort (G2 ≠ G8)
- [C] ISS-09 et ISS-15 séparées à tort (même groupe G3)
- [C] ISS-12 et ISS-14 regroupées à tort (G5 ≠ G2)
- [C] ISS-12 et ISS-19 regroupées à tort (G5 ≠ G8)
- [C] ISS-14 et ISS-19 regroupées à tort (G2 ≠ G8)

Erreurs du passage 3 :
- [A] ACC-02 : fausse alerte (« incomplete ») alors que l'exigence est ok
- [A] ACC-03 : fausse alerte (« incomplete ») alors que l'exigence est ok
- [A] ACC-10 : fausse alerte (« incomplete ») alors que l'exigence est ok
- [A] LKA-02 : fausse alerte (« non_testable ») alors que l'exigence est ok
- [A] LKA-03 : fausse alerte (« incomplete ») alors que l'exigence est ok
- [A] LKA-05 : fausse alerte (« non_testable ») alors que l'exigence est ok
- [B] LKA-01 / LKA-02 : fausse contradiction
- [B] AEB-03 / AEB-09 : fausse contradiction
- [C] ISS-02 et ISS-06 regroupées à tort (G2 ≠ G5)
- [C] ISS-02 et ISS-12 regroupées à tort (G2 ≠ G5)
- [C] ISS-02 et ISS-19 regroupées à tort (G2 ≠ G8)
- [C] ISS-03 et ISS-15 séparées à tort (même groupe G3)
- [C] ISS-06 et ISS-08 regroupées à tort (G5 ≠ G2)
- [C] ISS-06 et ISS-14 regroupées à tort (G5 ≠ G2)
- [C] ISS-06 et ISS-19 regroupées à tort (G5 ≠ G8)
- [C] ISS-08 et ISS-12 regroupées à tort (G2 ≠ G5)
- [C] ISS-08 et ISS-19 regroupées à tort (G2 ≠ G8)
- [C] ISS-09 et ISS-15 séparées à tort (même groupe G3)
- [C] ISS-12 et ISS-14 regroupées à tort (G5 ≠ G2)
- [C] ISS-12 et ISS-19 regroupées à tort (G5 ≠ G8)
- [C] ISS-14 et ISS-19 regroupées à tort (G2 ≠ G8)
