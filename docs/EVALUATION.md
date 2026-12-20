# Évaluation indépendante

Protocole avant notation : 100 scénarios originaux répartis en 10 familles, `examples/evaluation_scenarios.jsonl`. Relecture humaine indispensable : indépendance vis-à-vis du futur corpus réel non démontrée, certaines familles sont corrélées, la catégorie continuité comporte dix scénarios avec un tour précédent fixé. Séparer ces familles d'évaluation des futures données d'entraînement ; chercher les recouvrements avant tout test final. Ne pas entraîner sur ce fichier.

```
python lecon12.py examples/evaluation_scenarios.jsonl mini_llm.pt adapted_mini.pt --output evaluation.jsonl --seed 7 --max-tokens 64
python score_evaluation.py evaluation.jsonl evaluation.jsonl.key.json
```

Les scénarios comportent id, family, user et éventuellement history (paires user/assistant). Les prompts trop longs sont refusés avant génération. Les deux fichiers doivent être nouveaux ; deux checkpoints distincts par chemin et empreinte de fichier sont requis ; la clé conserve leur SHA-256. Des fichiers différents ne garantissent pas des poids différents. Le calcul de score refuse également un scénario dont les candidats n'ont pas le même prompt, historique et famille. Une empreinte SHA-256 dans la clé vérifie les champs id, user, history et answer inchangés lors de la notation ; ce n’est pas une signature ni une protection contre quelqu’un qui modifie les deux fichiers. Les anciennes clés sans empreinte doivent être régénérées.

Dans une copie du JSONL, ne modifier que les quatre champs de notes, de null à des entiers 0, 1 ou 2 ; puis lancer score_evaluation.py avec le chemin de cette copie et de la clé. Noter chaque réponse de 0 à 2, en aveugle avant de lire la clé : pertinence (répond à la demande), fluidité (langue lisible), cohérence (pas de contradiction), style (chaleureux, clair et approprié). 0 échec, 1 partiel, 2 satisfaisant. Critère provisoire choisi pour ce tutoriel : au moins 100 scénarios appariés par modèle et moyenne >=1,5 pour **chaque** critère, à faire approuver avant campagne de qualité. Comparer préentraînement et affinage ; une référence statistique plus élaborée reste à ajouter pour une étude scientifique. Les diagnostics automatiques (sortie vide, caractères de remplacement, répétition de mots) ne sont pas des notes. Ne pas publier de résultats humains inventés. Le corpus de démonstration vérifie le processus uniquement.
