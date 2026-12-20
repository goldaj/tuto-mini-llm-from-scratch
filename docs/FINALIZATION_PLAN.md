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
Étape 2 validée par le propriétaire. Profil CPU Python 3.12.10, versions directes et transitives fixées d'après les logs CI, environnement virtuel vierge et pip check dans la CI, guide PyCharm. Pas de hashes de roues ni de certification CUDA. Nouvelle CI vérifiée ci-dessous.

Étape 3 : CI 50523518789 en échec sur Ubuntu 26.04 (Python 3.12.10 indisponible). Correction b4799c5e748feea77f9eb36d6f67ac9f978380cb : runners ubuntu-24.04/windows-2025. La nouvelle CI a été vérifiée ci-dessous.

### Preuve de validation étape 3
CI https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50525193924 (révision 7cc3cf8f55c7b271a4a2275ad258e87ac4aa81d1) : succès sur Ubuntu 24.04 et Windows Server 2025, Python 3.12.10, installation neuve des dix paquets verrouillés, pip check sans conflit, compilation des 13 leçons, 32/32 tests sur chaque OS, préentraînement, reprise, stockage disque, affinage, évaluation et chat réussis.
Limites : versions verrouillées, pas de hashes des roues, version pip et image système non immuables, GPU non testé. Le test du chat est un smoke test, pas une preuve de qualité conversationnelle. Statut : étape 3 techniquement validée, soumise au propriétaire. Ne pas commencer l'étape 4 sans son accord explicite.

### Reprise suivante (après accord)
Étape 4 — corpus massifs. Examiner `mini_llm/corpus.py`, `mini_llm/tokenizer.py`, `mini_llm/token_store.py`, `mini_llm/training.py` et `lecon10.py` ; établir une référence mesurée de mémoire, puis traiter l'ingestion, la tokenisation et l'entraînement à mémoire bornée, sans modifier inutilement les premières leçons. Prévoir des tests de parité avec le petit corpus et des mesures sur corpus synthétique. Aucun travail d'étape 4 commencé.

## Étape 4 — corpus massifs
Accord du propriétaire : étapes 4–11 successives sans arrêt de validation. Mode `--token-store` : corpus JSONL sur SQLite (cache 2 Mio), index de fenêtres SQLite, tokens uint32 sur disque, limite 1 Mio par ligne, BPE appris sur un préfixe train de 64 Kio (approximation explicite). Manifeste de splits haché, pas de listes de documents en RAM. Mode historique conservé. Les partitions du mode disque utilisent un ordre de familles haché, distinct du mode RAM. Le test n'est pas encodé. Audit de proximité exhaustif non disponible dans ce mode. Tests de parité des fenêtres, séparation des documents et rejet des lignes trop grandes.
Mesure locale sur documents synthétiques de 400 caractères (tracemalloc, allocation Python de l'ingestion uniquement, exclut SQLite natif et entraînement) : 100 documents RAM 133 074 octets, SQLite 28 434 ; 10 000 RAM 12 750 140, SQLite 28 872. Le cache SQLite est borné séparément. Préparation du corpus démo context=128 : 2 000 fenêtres train et 501 validation. 35 tests découverts, 29 réussis et 6 ignorés faute de PyTorch local ; CI CPU complète à confirmer.

## Étape 5 — qualité des données
Politique de licences déclarées conservatrice et provenance obligatoire, validation commune RAM/disque, déduplication Unicode et refus des identifiants dupliqués, rapport par split/licence, compteur de doublons disque. Guide DATA_POLICY.md : contrôle humain des droits et audit des similarités à grande échelle restent indispensables. Tests locaux : 38 découverts, 32 réussis, 6 ignorés (PyTorch absent). Audit CLI démo exécuté sans le contrôle de proximité exhaustif.

## Étape 6 — entraînement
Paramètres lot/taux d'apprentissage validés et associés au checkpoint; journal JSONL de configuration/métriques, perplexité de validation, nombre de tokens, contrôle des pertes finies, guide TRAINING.md. Test de reprise CPU exacte à 3 pas contre 1+2, rejet d'une configuration de reprise différente. Local : 39 tests découverts, 32 réussis, 7 ignorés faute de PyTorch ; preuve de reprise à lire dans CI.

## Étape 7 — performances
Sélection CPU/CUDA explicite avec refus de CUDA indisponible, BF16 conditionné au support GPU, débit entraînement et pic d'allocation CUDA, benchmark JSON cache/non-cache avec échauffement et répétitions; exécution CPU ajoutée à CI. Guide PERFORMANCE.md. Local sans PyTorch : 41 tests découverts, 32 réussis, 9 ignorés. Mesures CPU à récupérer dans CI, GPU/BF16 à exécuter sur matériel compatible (pas de revendication d'accélération).

## Étape 8 — conversation
Affinage multi-tours compatible avec le format historique, supervision exclusive des réponses et tokens de fin, validation des rôles et longueurs, exemples originaux, session bornée par tours complets avec reset. Guide CONVERSATION.md. Tests du masque, historique et rejets ; local 44 découverts, 35 réussis, 9 ignorés faute de PyTorch. Qualité du style non démontrée par les démos.

## Étape 9 — évaluation
100 scénarios originaux en 10 familles; génération aveugle appariée, graines et limites de génération, diagnostics automatiques distincts de la note humaine; score CLI exige notes complètes et seuil provisoire de 1,5/2 par critère sur 100 scénarios. Guide EVALUATION.md et limites d'indépendance. Local 47 tests découverts, 38 réussis, 9 ignorés (PyTorch absent). La qualité conversationnelle n'est pas validée : aucune note humaine ni comparaison scientifique avec corpus réel.

## Étape 10 — pédagogie
Guide LEARNING_PATH.md : 13 leçons ordonnées, exemples concrets et exercices avec résultats attendus, instructions PyCharm; README et anciennes indications sur checkpoint/stockage mis à jour. Test de couverture des 13 leçons/exercices et présence des scripts. Local 48 tests découverts, 39 réussis et 9 ignorés faute de PyTorch ; recette de bout en bout prévue à l'étape 11.

## Étape 11 — recette
Recette automatisée `recette.py` dans un dossier temporaire, 01–13 : entraînement et reprise, stockage disque, dialogue, évaluation aveugle 100 scénarios / 200 réponses non notées, chat reset/quit, benchmark. La recette vérifie les fichiers générés, n'écrit pas de modèles dans le dépôt. Exécution locale --basic réussie ; 48 tests découverts, 39 réussis et 9 ignorés faute de PyTorch. CI avancée sur installation vierge CPU doit fournir la preuve complète. Guide ACCEPTANCE.md. Les critères scientifiques de qualité réelle et GPU restent ouverts.

### Correction de recette 9–11
CI 50546492309 : échec sur les deux OS car le motif générique evaluation*.jsonl de .gitignore excluait le fichier source examples/evaluation_scenarios.jsonl. Motifs des sorties ancrés à la racine ; les scénarios sont maintenant suivis. La CI de la révision corrigée doit couvrir les étapes 9, 10 et 11 avant clôture. Ce n'est pas un défaut de l'algorithme de scoring.

## Bilan technique — 2026-12-19
Le propriétaire a validé l'étape 3 et autorisé les étapes restantes. Les 11 étapes de développement sont traitées, avec les preuves CPU suivantes (révision et run push) :
| Étape | Commit | CI | Tests par OS |
|---|---|---|---:|
| 4 | a72159eb3dd69bf97248d44055bdd3a7a460e334 | [50546045077](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50546045077) | 35/35 |
| 5 | b4d163840b84339ac2444cb24e5ef6514074bc4f | [50546131083](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50546131083) | 38/38 |
| 6 | a13bda02acb2c2ae79979b3f52bd4b459a835f5e | [50546202590](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50546202590) | 39/39 |
| 7 | b94f95989acd5a426704f49620febeee93b90427 | [50546274878](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50546274878) | 41/41 |
| 8 | bf98acf18b9ec2b78b30e79d867d0991e8c4adbf | [50546347526](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50546347526) | 44/44 |
| 9–11, correction incluse | 38f2ce4cf5f80bd004f6e24454ce445c85305a2f | [50546742733](https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50546742733) | 48/48 |
Étapes 9 et 10 ont connu un échec lié au scénario ignoré par Git ; la preuve consolidée corrigée couvre les étapes 9–11. Les deux OS ont exécuté la recette complète 01–13, y compris 100 scénarios/200 réponses non notées sur chacun et test de reprise CPU exacte. Nul test PyTorch n'a été exécuté localement (dépendance absente) ; GitHub Actions fournit la preuve des tests avancés. Le code est sur la branche de PR #4, pas sur main.

**Mesures du run CPU étape 7** (16 tokens max, 3 répétitions, médiane, petit modèle démo) : Ubuntu 4 243 tokens/s sans cache et 4 720 avec cache ; Windows 4 641 et 5 091 respectivement. Mesures non extrapolables aux grands modèles, pas de benchmark CUDA. Le run de recette consolidée mesure aussi les deux variantes.

**Limites ouvertes au-delà de la recette technique** : GPU/BF16 non exécutés ; pas de qualité conversationnelle attestée, notes humaines absentes ; corpus réel à sélectionner et auditer (droits, provenance, similarités à grande échelle, familles de test indépendantes). Mesure locale de mémoire limitée aux allocations Python de l'ingestion, pas une preuve de RSS borné sur une campagne industrielle. Les seuils de qualité proposés sont provisoires. Ne pas annoncer un modèle conversationnel prêt pour la production. Ne pas fusionner automatiquement.
