# Mini Language Model, from scratch

Projet pédagogique Python/PyCharm pour construire progressivement un modèle de langage, **sans modèle préentraîné** (sans dépendances pour les leçons 01–04).

## Installation
[Guide PyCharm et environnement reproductible](docs/INSTALLATION.md). Profil CPU : Python 3.12.10 et `python -m pip install -r requirements-cpu.lock.txt`.

## Parcours complet
[Les 13 leçons, exercices et résultats attendus](docs/LEARNING_PATH.md). Commencer ici, puis ouvrir les scripts dans PyCharm.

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
Ouvrir `lecon04.py` dans PyCharm et cliquer Run. [Explications et exercices](docs/LECON04.md). [Parcours complet vers un mini cerveau conversationnel](docs/ROADMAP_JADE.md). L'attention de cette leçon est démonstrative, non entraînée.

## Leçons 05–13
[Guide pratique complet](docs/LECONS05_13.md) : attention entraînable, Transformer, BPE, corpus, préentraînement, personnalité, évaluation et chat local. PyTorch dès la leçon 05. Exemples synthétiques dans `examples/`. Aucun résultat de qualité conversationnelle certifié.

## Recette
`python recette.py --basic` pour 01–04 ; `python recette.py` après installation CPU pour les 13 leçons. [Guide de recette](docs/ACCEPTANCE.md).
