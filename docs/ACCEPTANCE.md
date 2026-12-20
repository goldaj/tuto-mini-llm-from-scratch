# Recette finale
Depuis un clone neuf, créer `.venv` Python 3.12.10 via PyCharm et installer le lock CPU, puis :
```
python -m pip check
python -m unittest discover -s tests -v
python recette.py
```
`python recette.py --basic` exécute seulement 01–04 sans PyTorch. La recette complète utilise le même interpréteur, un dossier temporaire neuf et le corpus synthétique fourni ; elle lance successivement les 13 leçons, préentraînement, reprise, mode disque, affinage multitours, 100 scénarios comparant deux checkpoints (4 tokens seulement pour vérifier le pipeline), chat avec reset et sortie, puis benchmark. Elle vérifie les artefacts produits et n'écrit pas de sortie dans le dépôt. La CI crée le venv avant installation et exécute la recette complète sur Windows et Linux.
 
La recette est technique : le corpus est volontairement minuscule et répétitif ; les sorties ne démontrent ni fluidité ni personnalité. Le protocole de notation complète et le benchmark CUDA restent à exécuter sur corpus approprié et matériel cible. Aucun poids entraîné n'est versionné. Ne pas fusionner automatiquement la PR.

## Preuve de validation
[CI 50546742733](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50546742733), commit 38f2ce4cf5f80bd004f6e24454ce445c85305a2f. Sur Ubuntu 24.04 et Windows Server 2025 : pip check sans conflit, 48 tests réussis, reprise CPU exacte, benchmark et recette 13 leçons OK avec 100 scénarios et 200 réponses non notées. Le modèle reste un jouet. L'échec antérieur du fichier scénario ignoré est corrigé.

## Audit du 19 décembre 2026
[CI 50548864834](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50548864834), commit c4809c7d8a2cdae09c68098c915d7e25997b17c5 : 53 tests réussis par OS, recette complète et pip check sur Linux et Windows. La CI PR 50548867761 est également verte. Voir [la dernière passe de contrôle](AUDIT_FINAL_2026-12-20.md) pour les vérifications de la révision suivante et la PR #4 pour la preuve CI correspondante.
