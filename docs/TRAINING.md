# Entraîner et reprendre une expérience
Sur le corpus de démonstration uniquement :
```
python lecon10.py examples/corpus_demo.jsonl --context 128 --dim 16 --layers 1 --steps 10 --batch-size 4 --learning-rate 0.001 --metrics run01.jsonl --output mini_llm.pt
python lecon10.py examples/corpus_demo.jsonl --context 128 --dim 16 --layers 1 --steps 20 --batch-size 4 --learning-rate 0.001 --metrics run02.jsonl --resume mini_llm.pt
```
Le journal est créé exclusivement (pas d'écrasement). Checkpoint et métriques doivent rester hors du dossier de stockage tokenisé. En mémoire, train et validation doivent chacun contenir au moins une fenêtre admissible ; réduire le contexte si nécessaire. Il contient configuration, empreinte du corpus, partitions, précision, appareil, pertes, perplexité sur lot de validation fixe et nombre de tokens traités. La validation n'est pas le test final. Le checkpoint atomique conserve poids, optimiseur, graines/états RNG, nombre de pas et paramètres de reprise. --steps est le total, pas le nombre de nouveaux pas. Pour une reprise du mode disque utiliser un nouveau dossier de magasin et le même corpus/seed. Pas de garantie bit à bit entre matériels ou versions. Deux tests dédiés comparent les poids d'une reprise CPU sur le même environnement à une exécution continue, en RAM et sur disque.

Les sorties checkpoint existantes sont refusées sauf reprise explicite dans le même fichier. Pour des essais répétés, choisir des sorties distinctes. Depuis cet audit, la répartition des familles en RAM utilise le rang SHA-256 du mode disque : les anciens checkpoints RAM peuvent être refusés en reprise si leur manifeste diffère ; ils restent chargeables pour l'inférence. Ne pas contourner le contrôle : repartir du corpus. L'estimation de perplexité vaut null dans le journal si l'exponentielle excède le budget numérique (perte > 700).

Affinage : `python lecon11.py mini_llm.pt examples/dialogues_demo.jsonl --epochs 3 --seed 7 --output jade_mini.pt`. La perte moyenne des dialogues train est affichée, les exemples sont contrôlés avant optimisation et le checkpoint conserve la graine et les empreintes des données et du parent. Ce n'est pas une perte de validation.
