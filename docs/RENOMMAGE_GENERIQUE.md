# Tutoriel générique — noms actuels et migration

Le 20 décembre 2026, le propriétaire a demandé de retirer toutes les références à une application particulière. Le tutoriel enseigne toujours les mêmes 25 leçons. Il ne contient aucun lien fonctionnel avec un projet applicatif externe : assistant, harness ou AI VTuber sont des exemples d’intégration.

## Noms actuels
- Bibliothèque des leçons 14–25 : `pretrained_llm/`.
- Dépendances facultatives : `requirements-pretrained.txt`.
- Suite de validation : `recette_pretrained.py` ; workflow `pretrained-smoke.yml`.
- Guide et preuves : [parcours modèles préentraînés](PARCOURS_MODELES_PREENTRAINES_14_25.md), [validation](VALIDATION_14_25.md), [feuille de route conversationnelle](ROADMAP_CONVERSATION.md).
- Exemples : `examples/personality_demo.json`, `examples/teacher_prompts_demo.jsonl`, `examples/training_demo.jsonl`.
- Les tests des 25 leçons suivent le nommage `test_leconNN.py`.

## Artefacts locaux déjà créés (facultatif)
Les anciens checkpoints ne sont pas supprimés, déplacés ou réentraînés automatiquement. Le nouveau nom de sortie par défaut de la leçon 11 est `adapted_mini.pt` ; les scripts acceptent toujours un checkpoint fourni explicitement. Les nouveaux répertoires d'exemple sont `model-artifacts/` et `model-runs/` ; les anciens répertoires locaux dont le nom se termine par `-artifacts` ou `-runs` restent ignorés par Git.

Le manifeste des poids utilise désormais `model-manifest.json`. Si un modèle avait déjà été importé, vérifier son intégrité avec la version antérieure du tutoriel, sauvegarder le dossier et renommer uniquement son manifeste racine vers `model-manifest.json`, sans modifier le contenu ni recalculer arbitrairement les empreintes. Vérifier la copie avec `python lecon15.py verify CHEMIN`. En cas de doute, importer à nouveau depuis la révision immuable dans un nouveau dossier. Les adaptateurs liés à l'empreinte du contenu du manifeste n’exigent pas de réentraînement si le contenu et les autres fichiers restent identiques. Les anciens profils de personnalité restent chargeables explicitement ; le nouveau défaut est un assistant générique.

Le serveur GGUF utilise par défaut l'alias `local-llm` ; transmettre explicitement `--model` si votre serveur utilise un autre alias. Aucun téléchargement, entraînement lourd ou déploiement n’est déclenché par ce renommage.

Les commits et preuves CI historiques sont conservés sans réécriture. La neutralité porte sur l’arbre de la version courante, non sur la suppression rétroactive de l’historique Git.
