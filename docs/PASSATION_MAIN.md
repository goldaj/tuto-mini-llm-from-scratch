# Passation — tutoriel Mini LLM from Scratch

Les 25 leçons sont réalisées ; la PR [#4](https://github.com/goldaj/tuto-mini-llm-from-scratch/pull/4) a été fusionnée sur `main` le 20 décembre 2026 (commit `32c8e0378d6b64ba03f455c04339f9e1a0288ddb`). Les quatre workflows post-fusion étaient [verts](https://github.com/goldaj/tuto-mini-llm-from-scratch/pull/4#issuecomment-7884538817). Le même jour, le propriétaire a demandé la neutralisation du tutoriel et autorisé sa fusion après validation des tests ; aucune autorisation générale pour les futures PR.

## Démarrage du prochain agent

1. Partir de la révision actuelle de `main` (`git switch main`, `git pull --ff-only` si l’arbre de travail est propre). Vérifier les workflows de ce SHA ; ne pas confondre les anciennes preuves avec la CI du dernier commit.
2. Lire [AGENTS.md](../AGENTS.md), [README](../README.md) et [l’historique](CHATGPT_PROJECT_HISTORY.md). Le contexte de discussion archivé est partiel.
3. Ne pas refaire les 25 leçons ni le plan de finalisation déjà traités. Préparer une nouvelle branche pour toute évolution, tester, documenter et pousser des commits distincts ; fusionner uniquement avec autorisation. Ne pas effacer d’anciennes branches ou preuves sans demande.
4. Le parcours privilégie PyCharm, des étapes courtes et l'explication des mécanismes avant l’exécution.

Le projet est générique : voir la [note de migration](RENOMMAGE_GENERIQUE.md) et les consignes AGENTS.md.

## Architecture et points d’entrée

| Périmètre | Où lire et travailler |
| --- | --- |
| 01–04 : statistiques, gradients manuels, contexte, attention | `lecon01.py` à `lecon04.py`, [parcours](LEARNING_PATH.md) |
| 05–13 : PyTorch, Transformer, tokenizer, corpus, apprentissage et chat | `lecon05.py` à `lecon13.py`, `mini_llm/`, `token_store.py`, [guide](LECONS05_13.md), [recette](ACCEPTANCE.md) |
| 14–19 : sélection, import vérifié, architecture compatible, comparaison, personnalité et corpus professeur | `lecon14.py` à `lecon19.py`, `pretrained_llm/`, [parcours modèles préentraînés](PARCOURS_MODELES_PREENTRAINES_14_25.md) |
| 20–25 : LoRA, PEFT, évaluation, mémoire, conversion et contrat applicatif | `lecon20.py` à `lecon25.py`, `pretrained_llm/`, [validation](VALIDATION_14_25.md) |
| Audits et décisions | [Plan](FINALIZATION_PLAN.md), [audit transversal](AUDIT_TUTORIEL_2026-12-19.md), [audit final](AUDIT_FINAL_2026-12-20.md) |

## Reproduire les contrôles

Depuis la racine, avec Python 3.12.10 et un environnement virtuel neuf, voir [INSTALLATION.md](INSTALLATION.md).

```bash
python -m pip install -r requirements-cpu.lock.txt
python -m pip check
python -m unittest discover -s tests -v
python recette.py --basic
python recette.py
python -m pip install -r requirements-pretrained.txt
python -m pip check
python -m unittest discover -s tests -v
python lecon16.py
python recette_pretrained.py
```

Le profil CPU historique est verrouillé ; le second profil fixe ses dépendances directes, pas toutes les transitives. Les recettes emploient des fixtures synthétiques et un serveur de test local si nécessaire. Pour la preuve de CI, voir [VALIDATION_14_25.md](VALIDATION_14_25.md) et [Actions](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions). Avant intégration, la révision `a304b33adf7acdb1285876d078beedb1f5751594` a six workflows verts ([push historique](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607529994), [push modèles préentraînés](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607530015), [PR historique](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607533867), [PR modèles préentraînés](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607533816), [checks](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607533854), [lessons](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607533832)) : 75/75 tests du profil complet sur Windows/Linux, profil historique 72 réussis et 3 ignorés (extensions non installées).

## Restant à faire : une campagne réelle, distincte du tutoriel

- Mesurer RAM, disque, CPU/GPU et latence du poste cible. Choisir les candidats adaptés au matériel et fixer la révision et la licence de chaque modèle.
- Télécharger les poids seulement avec accord et budget disque suffisants. Comparer les modèles locaux, définir un profil système et une grille indépendante de qualité ; conserver les résultats, y compris les échecs.
- Si nécessaire, préparer un corpus licite, relu et séparé des évaluations ; entraîner un petit adaptateur LoRA/PEFT et comparer avant/après. CUDA/QLoRA sur matériel cible reste à tester.
- Valider la conversion GGUF et l’inférence locale avec les outils réels, la RAM et la latence. L’intégration à un harness externe est décrite par un contrat générique ; aucune application particulière n’est modifiée.
- Aucun modèle sélectionné n’est encore validé par une notation humaine réelle. Les tests de parité, d’entraînement et de fusion sur modèles miniatures ne prouvent pas la qualité conversationnelle d'un grand modèle. Ne pas publier de poids, de conversations privées ou de secrets. Aucune dépense GPU ni campagne distante n’est implicitement autorisée.

La prochaine étape dépend donc de la machine cible, des données disponibles et de l’accord du propriétaire, pas d’une leçon manquante.

## 2026-12-26 — QA indépendante des leçons

Neuf tests natifs et deux comparaisons sur trois fichiers de référence réussis, avec 19 cas de notation et 20 de corpus. Les leçons et workflows restent inchangés. Voir le [guide](../PROJECT_TOOLKIT.md). La CI native conserve ses tests pédagogiques sur CPU. L’autorisation concerne cette intégration.
