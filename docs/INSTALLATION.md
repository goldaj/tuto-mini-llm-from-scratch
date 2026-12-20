# Installation reproductible dans PyCharm

## Profil de référence CPU
Python 3.12.10, 64 bits, Windows ou Linux. Les leçons 01–04 utilisent uniquement la bibliothèque standard. Les leçons 05–06, 08 et 10–13 nécessitent PyTorch. Les leçons 07 et 09 ainsi que le calcul des scores sont autonomes.

1. Installer Python 3.12.10 depuis python.org.
2. Ouvrir le dossier du dépôt dans PyCharm.
3. Settings > Project > Python Interpreter > Add Interpreter > Add Local Interpreter > Virtualenv. Choisir Python 3.12.10 et le dossier .venv, sans hériter des paquets système.
4. Dans le terminal PyCharm, vérifier `python --version` et `python -c "import sys; print(sys.executable)"`. Le chemin doit pointer vers .venv.
5. Pour les leçons avancées : `python -m pip install -r requirements-cpu.lock.txt`.
6. Vérifier `python -m pip check`, puis `python -m unittest discover -s tests -v`.

Le fichier lock fixe les versions directes et transitives observées lors de la CI précédente. Il ne contient pas de hashes de roues et ne garantit pas une reproduction binaire. Les roues CPU diffèrent selon l'OS. Ne pas installer les dépendances globalement.

## GPU
Créer un environnement virtuel séparé. Choisir la roue CUDA compatible avec le pilote via https://pytorch.org/get-started/previous-versions/ (PyTorch 2.6.0), puis vérifier `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`. Le profil GPU n'est pas certifié par la CI CPU et doit être verrouillé et validé sur le matériel cible à l'étape 7. Ne pas mélanger roues CPU et CUDA.

## Diagnostic
Si PyCharm ne trouve pas torch, vérifier l'interpréteur du projet et de la configuration Run. Si pip check signale un conflit, recréer .venv plutôt que modifier au hasard les versions. Pour les leçons 01–04, aucune installation pip n'est nécessaire.

## Environnement CI
Les runners sont fixés à Ubuntu 24.04 et Windows Server 2025, plutôt qu'aux alias latest. La campagne 50523518789 a échoué sur Ubuntu 26.04 car Python 3.12.10 n'était pas disponible via setup-python. CI https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50525193924 (révision 7cc3cf8f55c7b271a4a2275ad258e87ac4aa81d1) : succès sur Ubuntu 24.04 et Windows Server 2025, Python 3.12.10, installation neuve des dix paquets verrouillés, pip check sans conflit, compilation des 13 leçons, 32/32 tests sur chaque OS, préentraînement, reprise, stockage disque, affinage, évaluation et chat réussis.

Le lock est la référence CPU ; `requirements-advanced.txt` est un fichier historique de dépendance directe, pas une alternative reproductible. Les versions de pip peuvent différer et le système hébergé reçoit des mises à jour. PyTorch peut émettre un avertissement non bloquant sur NumPy absent (les tests n'en dépendent pas). Les actions checkout/setup-python émettent aussi un avertissement Node.js 20 ; leur modernisation devra être testée séparément.
