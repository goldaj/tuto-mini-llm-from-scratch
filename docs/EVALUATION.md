# Évaluation indépendante

Protocole avant notation : 100 scénarios originaux répartis en 10 familles, `examples/evaluation_scenarios.jsonl`. Relecture humaine indispensable : indépendance vis-à-vis du futur corpus réel non démontrée, certaines familles sont corrélées, la catégorie continuité teste surtout le rappel dans un message. Séparer ces familles d'évaluation des futures données d'entraînement ; chercher les recouvrements avant tout test final. Ne pas entraîner sur ce fichier.

```
python lecon12.py examples/evaluation_scenarios.jsonl mini_llm.pt jade_mini.pt --output evaluation.jsonl --seed 7 --max-tokens 64
python score_evaluation.py evaluation.jsonl evaluation.jsonl.key.json
```

Noter chaque réponse de 0 à 2, en aveugle avant de lire la clé : pertinence (répond à la demande), fluidité (langue lisible), cohérence (pas de contradiction), style (chaleureux, clair et approprié). 0 échec, 1 partiel, 2 satisfaisant. Critère provisoire choisi pour ce tutoriel : au moins 100 scénarios appariés par modèle et moyenne >=1,5 pour **chaque** critère, à faire approuver avant campagne de qualité. Comparer préentraînement et affinage ; une référence statistique plus élaborée reste à ajouter pour une étude scientifique. Les diagnostics automatiques (sortie vide, caractères de remplacement, répétition de mots) ne sont pas des notes. Ne pas publier de résultats humains inventés. Le corpus de démonstration vérifie le processus uniquement.
