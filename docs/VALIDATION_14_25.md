# Validation et passation : leçons 14–25

12 commits pédagogiques séparés, chacun contrôlé localement puis par CI. Sur le commit `ccb3851f5a70d48eb462cfd90ed6a71c5eaac832`, profil modèles préentraînés CPU Python 3.12.10 : 75/75 tests sur Ubuntu 24.04 et Windows Server 2025, pip check sans conflit, parité Qwen3, entraînement et rechargement PEFT miniature, fusion réelle, recette 14–25. Profil historique : 72/75 tests réussis, trois tests du profil modèles préentraînés ignorés faute de Transformers/PEFT, recette 01–13 avec 100 scénarios/200 réponses non notées réussie sur les deux OS.

| Leçon | Commit | CI push | Résultat |
| --- | --- | --- | --- |
| 14 | `146f694` | [50606371430](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606371430) | Vert |
| 15 | `602bea8` | [50606441472](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606441472) | Vert |
| 16 | `2e092ab` | [50606527731](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606527731) / [50606527710](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606527710) | Vert |
| 17 | `6768343` | [50606621472](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606621472) / [50606621453](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606621453) | Vert |
| 18 | `ff3bb0d` | [50606667900](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606667900) / [50606667931](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606667931) | Vert |
| 19 | `997b102` | [50606747868](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606747868) / [50606747859](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606747859) | Vert |
| 20 | `0935913` | [50606790775](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606790775) / [50606790753](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606790753) | Vert |
| 21 | `856b52e` | [50606911418](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606911418) / [50606911482](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606911482) | Vert |
| 22 | `00c09f4` | [50606962957](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606962957) / [50606962953](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50606962953) | Vert |
| 23 | `354a7d2` | [50607016619](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607016619) / [50607016632](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607016632) | Vert |
| 24 | `3c84eec` | [50607102267](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607102267) / [50607102253](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607102253) | Vert |
| 25 | `ccb3851` | [50607250220](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607250220) / [50607250101](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50607250101) | Vert |

## Reprise par un autre agent
- Lire README.md, PARCOURS_MODELES_PREENTRAINES_14_25.md et AGENTS.md. Conserver les deux profils et recettes ; les tests doivent rester hors ligne (seul un serveur HTTP de test loopback est utilisé).
- Installer le profil CPU puis les dépendances du profil modèles préentraînés ; le lock CPU historique ne change pas. Les dépendances du profil modèles préentraînés directes sont fixées mais leurs transitives ne sont pas un lock complet.
- Premier essai réel volontaire : mesurer matériel, choisir les candidats, télécharger des poids réels via 15, comparer les modèles, personnaliser d'abord avec le profil système. N'affiner que si le protocole et le matériel le justifient.
- Les tests des leçons 14–25 ont réellement utilisé une fixture Qwen3 miniature initialisée de zéro, pas les poids publics des grands modèles. Le téléchargement réel, la conversion GGUF avec les binaires externes, CUDA/QLoRA, les performances du PC et la notation humaine restent à effectuer. Le corpus professeur doit être relu ; aucune conversation privée versionnée. La leçon 25 fournit l'interface d'intégration, pas une modification d’un dépôt applicatif externe. Ne pas fusionner automatiquement.

## Intégration autorisée (2026-12-20)
Les six workflows push/PR du commit `a304b33adf7acdb1285876d078beedb1f5751594` sont verts. L’autorisation explicite de fusion de la PR #4 est consignée dans [l’historique](CHATGPT_PROJECT_HISTORY.md) ; elle ne vaut pas pour les futures PR. Voir la [passation courante](PASSATION_MAIN.md) pour les vérifications sur main et les suites.
