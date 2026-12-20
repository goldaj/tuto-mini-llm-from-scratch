# Passation — tutoriel Mini LLM et Jade

Dernière décision du propriétaire : 20 décembre 2026, intégration de la PR [#4](https://github.com/goldaj/tuto-mini-llm-from-scratch/pull/4) sur `main` autorisée. Les 25 leçons sont réalisées. Cette décision remplace le maintien en brouillon de cette PR, pas la règle d’autorisation des futures fusions.

## Démarrage du prochain agent

1. Vérifier sur GitHub que la PR #4 est fusionnée, puis partir de la révision actuelle de `main` (`git switch main`, `git pull --ff-only` si l’arbre de travail est propre). Vérifier les workflows de ce SHA ; ne pas confondre les anciennes preuves avec la CI du dernier commit.
2. Lire [AGENTS.md](../AGENTS.md), [README](../README.md) et [l’historique](CHATGPT_PROJECT_HISTORY.md). Le contexte de discussion archivé est partiel.
3. Ne pas refaire les 25 leçons ni le plan de finalisation déjà traités. Préparer une nouvelle branche pour toute évolution, tester, documenter et pousser des commits distincts ; fusionner uniquement avec autorisation. Ne pas effacer d’anciennes branches ou preuves sans demande.
4. Le parcours de Jason privilégie PyCharm, des étapes courtes et l'explication des mécanismes avant l’exécution.

## Architecture et points d’entrée

| Périmètre | Où lire et travailler |
| --- | --- |
| 01–04 : statistiques, gradients manuels, contexte, attention | `lecon01.py` à `lecon04.py`, [parcours](LEARNING_PATH.md) |
| 05–13 : PyTorch, Transformer, tokenizer, corpus, apprentissage et chat | `lecon05.py` à `lecon13.py`, `mini_llm/`, `token_store.py`, [guide](LECONS05_13.md), [recette](ACCEPTANCE.md) |
| 14–19 : sélection, import vérifié, architecture compatible, comparaison, personnalité et corpus professeur | `lecon14.py` à `lecon19.py`, `jade_llm/`, [parcours Jade](PARCOURS_JADE_14_25.md) |
| 20–25 : LoRA, PEFT, évaluation, mémoire, conversion et contrat applicatif | `lecon20.py` à `lecon25.py`, `jade_llm/`, [validation](VALIDATION_JADE_14_25.md) |
| Audits et décisions | [Plan](FINALIZATION_PLAN.md), [audit transversal](AUDIT_TUTORIEL_2026-12-19.md), [audit final](AUDIT_FINAL_2026-12-20.md) |

## Reproduire les contrôles

Depuis la racine, avec Python 3.12.10 et un environnement virtuel neuf, voir [INSTALLATION.md](INSTALLATION.md).

```bash
python -m pip install -r requirements-cpu.lock.txt
python -m pip check
python -m unittest discover -s tests -v
python recette.py --basic
python recette.py
python -m pip install -r requirements-jade.txt
python -m pip check
python -m unittest discover -s tests -v
python lecon16.py
python recette_jade.py
```

Le profil CPU historique est verrouillé ; le second profil fixe ses dépendances directes, pas toutes les transitives. Les recettes emploient des fixtures synthétiques et un serveur de test local si nécessaire. Pour la preuve de CI, voir [VALIDATION_JADE_14_25.md](VALIDATION_JADE_14_25.md) et [Actions](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions). Avant intégration, la révision `a304b33adf7acdb1285876d078beedb1f5751594` a six workflows verts ([push historique](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607529994), [push Jade](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607530015), [PR historique](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607533867), [PR Jade](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607533816), [checks](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607533854), [lessons](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607533832)) : 75/75 tests du profil complet sur Windows/Linux, profil historique 72 réussis et 3 ignorés (extensions non installées).

## Restant à faire : une campagne réelle, distincte du tutoriel

- Mesurer RAM, disque, CPU/GPU et latence du PC de Jade. Choisir les candidats adaptés au matériel et fixer la révision et la licence de chaque modèle.
- Télécharger les poids seulement avec accord et budget disque suffisants. Comparer les modèles locaux, définir un profil système et une grille indépendante de qualité ; conserver les résultats, y compris les échecs.
- Si nécessaire, préparer un corpus licite, relu et séparé des évaluations ; entraîner un petit adaptateur LoRA/PEFT et comparer avant/après. CUDA/QLoRA sur matériel cible reste à tester.
- Valider la conversion GGUF et l’inférence locale avec les outils réels, la RAM et la latence. L’intégration applicative Jade est décrite par un contrat, mais n’a pas été effectuée dans son dépôt.
- Aucun modèle sélectionné n’est encore validé par une notation humaine réelle. Les tests de parité, d’entraînement et de fusion sur modèles miniatures ne prouvent pas la qualité conversationnelle d'un grand modèle. Ne pas publier de poids, de conversations privées ou de secrets. Aucune dépense GPU ni campagne distante n’est implicitement autorisée.

La prochaine étape dépend donc de la machine cible, des données disponibles et de l’accord du propriétaire, pas d’une leçon manquante.
