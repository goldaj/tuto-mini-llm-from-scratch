# Leçon 04 — apprendre à regarder le contexte

## Objectif
Dans la leçon 03, le modèle concaténait trois caractères. Ici, chaque position peut consulter toutes les positions précédentes et leur attribuer des poids différents.

## Dans PyCharm
Ouvre lecon04.py puis Run. Aucun paquet à installer. Observe les quatre lignes de poids : les zéros à droite empêchent de lire le futur. Lance ensuite `python -m unittest discover -s tests -v`.

## Comprendre le calcul
Une query représente ce que la position cherche ; une key ce que chaque position propose ; une value l'information à récupérer. Dans cet exemple, nous utilisons les mêmes vecteurs pour les trois, uniquement pour rendre le calcul lisible.
1. Produit scalaire : multiplie les composantes correspondantes et additionne.
2. Divise par la racine de la dimension pour stabiliser les scores.
3. Softmax sur le préfixe : transforme les scores en poids positifs dont la somme vaut 1.
4. Somme pondérée des values : nouveau vecteur de contexte.

Exemple : deux scores identiques donnent deux poids de 0,5. Avec des values 2 et 4, la sortie vaut 3.

## À toi de jouer
Modifie le dernier vecteur : les sorties des trois premières positions doivent rester identiques. Modifie ensuite la première key : les poids des positions suivantes peuvent changer. Essaie des queries nulles pour obtenir une moyenne uniforme.

## Limites
Ce programme calcule une attention causale mais n'entraîne aucun poids et ne génère pas de texte. Il n'est pas encore un Transformer. La prochaine leçon introduira les projections Q/K/V entraînables, les positions et la rétropropagation. Les tests ajoutés contrôlent le masque, la normalisation, la stabilité et les dimensions ; leur exécution CI reste à vérifier.
