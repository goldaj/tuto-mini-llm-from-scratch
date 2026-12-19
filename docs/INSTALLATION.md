# Installation reproductible dans PyCharm

## Profil de référence CPU
Python 3.12.10, 64 bits, Windows ou Linux. Les leçons 01–04 utilisent uniquement la bibliothèque standard. Les leçons 05–13 nécessitent PyTorch.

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
Les runners sont fixés à Ubuntu 24.04 et Windows Server 2025, plutôt qu'aux alias latest. La campagne 50523518789 a échoué sur Ubuntu 26.04 car Python 3.12.10 n'était pas disponible via setup-python. Le changement de runner doit être validé par une nouvelle CI.
