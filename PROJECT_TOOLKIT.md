# Vérifier hors ligne la notation et les contrôles de corpus

Base de comparaison sur `main` au commit `9681e96cc4329a78a41a4d52b982d8ec1630bb4f`. Le 26 décembre 2026, capacité `ai-paired-human-review`, `ai-corpus-contamination-audit` vérifiée sur Agent Toolkit 0.11.2 au commit `6f062ab9cd5f95a2b392f852193d694fb3625d2d`. Contrôle local facultatif avec Git et un clone privé autorisé. Aucun accès privé requis dans la CI publique.

## Reproduire depuis la racine

```powershell
$env:AGENT_TOOLKIT_DIR = 'D:\chemin\agent-toolkit'
python -B -m unittest discover -s tests -p test_evaluation.py -q
python -B -m unittest discover -s tests -p test_corpus_overlap.py -q
python -B tools/check_toolkit.py
```

Neuf tests natifs et deux comparaisons sur trois fichiers de référence réussis, avec 19 cas de notation et 20 de corpus. Les leçons et workflows restent inchangés. Utiliser Python 3.11 et Git. Le profil récupère les trois fichiers depuis HEAD et compare les fichiers locaux en tolérant CRLF. Les comparateurs vérifient les blobs source avant d’exécuter les seules fonctions relues. Tout changement de source demande une nouvelle vérification. Cas synthétiques valides et invalides, aucune mesure de qualité linguistique. Le profil n’entraîne ni ne charge de modèle. Les workflows de démonstration CPU existants restent distincts et ne dépendent pas du clone privé.

## Maintenance

Le profil reste dans ce dépôt. Aucun changement de l’outil générique. Conserver les deux commandes, vérifier le catalogue, les tests et les écarts avant un changement de SHA. Aucune synchronisation automatique. La réversion de la PR retire uniquement le contrôle optionnel et sa documentation.
