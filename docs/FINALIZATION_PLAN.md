# Plan de finalisation — validation par le propriétaire

Une étape à la fois. Ne pas commencer la suivante sans accord explicite. Conserver les preuves, distinguer code écrit et résultats exécutés.

| Étape | Critère de sortie |
|---|---|
| 1 Stabilisation | CI complète verte sur Windows/Linux, régressions corrigées |
| 2 Architecture | Modules réutilisables, responsabilités, types, tests |
| 3 Environnement | Installation reproductible, verrouillage des dépendances |
| 4 Corpus massifs | Préparation et entraînement à mémoire bornée |
| 5 Qualité des données | Licences, provenance, déduplication et partitions |
| 6 Entraînement | Configurations, métriques, checkpoints et reprise |
| 7 Performance | Mesures CPU/GPU, cache et précision mixte |
| 8 Conversation | Dialogues multitours, personnalité et cohérence |
| 9 Évaluation | Scénarios indépendants, seuils et comparaisons |
| 10 Pédagogie | Treize leçons progressives, exercices et explications |
| 11 Recette | Installation vierge jusqu'au chat local |

## Étape 1 — preuve de stabilisation

Révision de référence : 30e84e5f028d65634c3f29e57f74e15f79f5271c.
CI : https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50522124927
Résultat : 28 tests réussis sur chacun des deux OS. Préentraînement, reprise, stockage disque, affinage, évaluation et chat réussis. Test de parité du cache réussi.
La régression de la leçon 01 et l'erreur Unicode Windows ne sont plus reproduites dans cette campagne.
Limites : corpus jouet, CPU, pas de benchmark exécuté, pas de preuve de qualité conversationnelle ni de reprise bit à bit. Les tests ne couvrent pas tous les cas possibles.
Statut : étape 1 proposée à validation du propriétaire. Ne pas fusionner automatiquement.

## Étape 2 — architecture
Étape 1 validée par le propriétaire. Extraction du package mini_llm (attention, modèle, tokenizer, checkpoint, génération), conservation des points d'entrée et imports historiques, sauvegarde commune et tests d'architecture. Typage partiel ; modules de données et entraînement encore dans les leçons. CI de la refactorisation à vérifier avant clôture.

Suite étape 2 : extraction batching, corpus, token_store, training et dialogue ; TrainingConfig typée, CLI séparées, tests d'API et compilation de toutes les leçons. Les leçons 01–04 restent autonomes par choix pédagogique. Les annotations publiques ont été renforcées mais aucun contrôle statique exhaustif n'est revendiqué. CI à vérifier avant validation.

### Preuve de validation étape 2
CI https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50522823968 (révision 79ac7df3432be075598be1cc125465da51d30497) : 32 tests réussis sur chaque OS, chaîne smoke complète réussie. Étape proposée à validation du propriétaire pour le périmètre de modularisation réalisé ; typage exhaustif non vérifié, aucune preuve GPU. Ne pas commencer étape 3 sans accord.

## Étape 3 — environnement
Étape 2 validée par le propriétaire. Profil CPU Python 3.12.10, versions directes et transitives fixées d'après les logs CI, environnement virtuel vierge et pip check dans la CI, guide PyCharm. Pas de hashes de roues ni de certification CUDA. Nouvelle CI à vérifier avant validation.

Étape 3 : CI 50523518789 en échec sur Ubuntu 26.04 (Python 3.12.10 indisponible). Correction b4799c5e748feea77f9eb36d6f67ac9f978380cb : runners ubuntu-24.04/windows-2025. Attendre la nouvelle CI avant validation.
