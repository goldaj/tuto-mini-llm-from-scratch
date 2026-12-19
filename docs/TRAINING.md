# Entraîner et reprendre une expérience
Sur le corpus de démonstration uniquement :
```
python lecon10.py examples/corpus_demo.jsonl --context 128 --dim 16 --layers 1 --steps 10 --batch-size 4 --learning-rate 0.001 --metrics run01.jsonl --output mini_llm.pt
python lecon10.py examples/corpus_demo.jsonl --context 128 --dim 16 --layers 1 --steps 20 --batch-size 4 --learning-rate 0.001 --metrics run02.jsonl --resume mini_llm.pt
```
Le journal est créé exclusivement (pas d'écrasement). Il contient configuration, empreinte du corpus, partitions, précision, appareil, pertes, perplexité sur lot de validation fixe et nombre de tokens traités. La validation n'est pas le test final. Le checkpoint atomique conserve poids, optimiseur, graines/états RNG, nombre de pas et paramètres de reprise. --steps est le total, pas le nombre de nouveaux pas. Pour une reprise du mode disque utiliser un nouveau dossier de magasin et le même corpus/seed. Pas de garantie bit à bit entre matériels ou versions. Un test dédié compare les poids d'une reprise CPU sur le même environnement à une exécution continue.
