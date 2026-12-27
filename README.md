# Mini Language Model, from scratch

Projet pédagogique Python/PyCharm pour construire progressivement un modèle de langage, **sans modèle préentraîné pour les leçons 01–13**, puis avec une extension facultative de personnalisation de poids ouverts (14–25). Les leçons 01–04 restent sans dépendances.

## Reprendre le projet
[Passation et état courant pour le prochain agent](docs/PASSATION_MAIN.md) · [Instructions AGENTS.md](AGENTS.md) · [Résultats de validation 14–25](docs/VALIDATION_14_25.md).

## Installation
[Guide PyCharm et environnement reproductible](docs/INSTALLATION.md). Profil CPU : Python 3.12.10 et `python -m pip install -r requirements-cpu.lock.txt`.

## Parcours complet
[Première partie : les 13 leçons de zéro](docs/LEARNING_PATH.md). Commencer ici, puis ouvrir les scripts dans PyCharm. [Deuxième partie : leçons 14–25 — adaptation de modèles préentraînés](docs/PARCOURS_MODELES_PREENTRAINES_14_25.md). Chaque partie a sa propre suite de validation. Le tutoriel reste indépendant de toute application : la leçon 25 illustre une interface générique pour un assistant, un harness ou un AI VTuber.

## Exécuter dans PyCharm

- **Leçon 1 :** ouvrir `lecon01.py` puis cliquer Run (bigramme par comptage).
- **Leçon 2 :** ouvrir `lecon02.py` puis cliquer Run. Cette fois, les probabilités proviennent de **poids numériques entraînables** appris par gradient et softmax, avec perte d'entropie croisée sur le texte. Le programme affiche la perte d'entraînement, la perte de validation, la perplexité et un exemple généré, puis exporte `modele_softmax.json`.

- **Leçon 3 :** ouvrir `lecon03.py` puis cliquer Run : embeddings entraînables, contexte causal de 3 caractères, couche cachée tanh, comparaison à un unigramme et bigramme lissés sur la même validation. Documentation : [Leçon 03](docs/LECON03.md).

Depuis le terminal :

```bash
python lecon02.py --epochs 200 --learning-rate 2 --seed 7
python lecon03.py --epochs 10 --context 3 --dim 4 --hidden 16 --seed 7
python -m unittest discover -s tests -v
```

Le modèle de la leçon 2 est une couche linéaire one-hot vers softmax : **pas un Transformer et pas encore un LLM moderne**. La séparation entraînement/validation se fait par phrases/lignes distinctes, pas par caractères contigus, afin de limiter la fuite de données. Les caractères de validation absents du vocabulaire d'entraînement ne peuvent pas être évalués : le rapport indique la couverture.

Leçon détaillée : [docs/LECON02.md](docs/LECON02.md). Les sorties de modèles générées sont personnelles et non destinées au dépôt.

## Progression
Les leçons 04–13 sont présentes. Leçon 03 est un MLP à contexte fixe, pas de l'attention.

## Leçon 04 et objectif conversationnel
Ouvrir `lecon04.py` dans PyCharm et cliquer Run. [Explications et exercices](docs/LECON04.md). [Parcours complet vers un mini cerveau conversationnel](docs/ROADMAP_CONVERSATION.md). L'attention de cette leçon est démonstrative, non entraînée.

## Leçons 05–13
[Guide pratique complet](docs/LECONS05_13.md) : attention entraînable, Transformer, BPE, corpus, préentraînement, personnalité, évaluation et chat local. PyTorch dès la leçon 05. Exemples synthétiques dans `examples/`. Aucun résultat de qualité conversationnelle certifié.

## Recette
`python recette.py --basic` pour 01–04 ; `python recette.py` après installation CPU pour les 13 leçons. [Guide de recette](docs/ACCEPTANCE.md).

## Leçons 14–25 : personnaliser un modèle à poids ouverts
Installer le profil CPU puis `python -m pip install -r requirements-pretrained.txt`. Voir le [parcours modèles préentraînés](docs/PARCOURS_MODELES_PREENTRAINES_14_25.md). `python recette_pretrained.py` vérifie les fixtures hors ligne ; les téléchargements et le modèle réel sont des étapes volontaires.

## Licence

Le code et les leçons créés par goldaj sont sous [licence MIT](LICENSE). Le [corpus de démonstration](examples/corpus_demo.jsonl) reste sous CC0-1.0, comme indiqué dans chaque exemple. Les modèles préentraînés et les jeux de données de tiers conservent leurs propres licences.
