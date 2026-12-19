# Recette finale
Depuis un clone neuf, créer `.venv` Python 3.12.10 via PyCharm et installer le lock CPU, puis :
```
python -m pip check
python -m unittest discover -s tests -v
python recette.py
```
`python recette.py --basic` exécute seulement 01–04 sans PyTorch. La recette complète utilise le même interpréteur, un dossier temporaire neuf et le corpus synthétique fourni ; elle lance successivement les 13 leçons, préentraînement, reprise, mode disque, affinage multitours, 100 scénarios comparant deux checkpoints (4 tokens seulement pour vérifier le pipeline), chat avec reset et sortie, puis benchmark. Elle vérifie les artefacts produits et n'écrit pas de sortie dans le dépôt. La CI crée le venv avant installation et exécute la recette complète sur Windows et Linux.
 
La recette est technique : le corpus est volontairement minuscule et répétitif ; les sorties ne démontrent ni fluidité ni personnalité. Le protocole de notation complète et le benchmark CUDA restent à exécuter sur corpus approprié et matériel cible. Aucun poids entraîné n'est versionné. Ne pas fusionner automatiquement la PR.
