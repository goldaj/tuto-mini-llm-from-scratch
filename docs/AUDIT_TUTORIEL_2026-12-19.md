# Audit transversal des 13 leçons — 2026-12-19

Périmètre : branche de la PR #4, scripts 01–13, modules partagés, données de démonstration, tests, recette, CI, documentation. Point de départ : 2e176e565889b2090a76b7df722ae52ccf7f1edb. Ne pas confondre cet audit de code avec une validation scientifique ou un entraînement de production.

| Priorité | Leçon / domaine | Défaut constaté | Correction |
| --- | --- | --- | --- |
| Haute | 02–03 | Perte plafonnée par le logarithme d'une probabilité écrêtée ; gradient et objectif divergent aux extrêmes | NLL log-sum-exp stable, cas extrêmes testés |
| Moyenne | 02–04 | Indices négatifs acceptés, normalisation Unicode non canonique, contexte invalide, scores non finis | Validations précoces et NFC |
| Moyenne | 01, 05–08 | Exercices demandant de modifier le code source ; sorties peu explicites | Arguments, pertes avant/après, dimensions, octets/fusions et cibles |
| Haute | 07 | Décodage d'un itérateur consommé lors de validation ; booléens et fusions répétées acceptés | Parcours unique et contrôles stricts |
| Haute | 09 | Déduplication pouvait masquer une famille concurrente ; stratégies de partition RAM/disque divergentes | Refus des conflits, rang commun déterministe |
| Haute | 10–11 | Risque d'écraser les sources/checkpoints ; perplexité plafonnée sans indication ; affinage sans traçabilité suffisante | Protection des sorties, null si exponentielle hors budget, validation préalable, perte et empreintes |
| Haute | 12 | Notes non liées à la réponse originale, scénario sans ID stable, troncature silencieuse, continuité monologue | Empreintes, métadonnées, refus si contexte insuffisant, dix historiques à deux tours |
| Moyenne | 13 | Erreur d'index si cache vide ; logits non finis mal diagnostiqués ; caractères de contrôle affichés directement | Validations, stabilisation logits, affichage neutralisé |
| Moyenne | Documentation / recette | Index RAM obsolète, copie de la leçon 01 pour isoler sa sortie, contrôle d'une seule note | Guides mis à jour, arguments, recette vérifie empreintes et quatre notes nulles |

## Vérifications et passation

- Local : Python sans PyTorch ; `python -m unittest discover -s tests -v` et `python recette.py --basic` ; 53 tests découverts, 44 réussis et 9 ignorés faute de PyTorch avant envoi CI. Ne pas assimiler aux tests complets.
- CI CPU : vérifier les deux OS et la recette complète sur la révision de cet audit ; les anciennes preuves ne certifient pas cette révision. La PR reste brouillon.
- Compatibilité : les anciennes clés de notation sans empreinte sont refusées ; les anciens checkpoints RAM restent utilisables en inférence mais peuvent ne plus être compatibles avec la reprise (manifeste différent). Les sorties existantes sont protégées : nouveau nom ou reprise explicite.
- Limites conservées : aucune campagne humaine, GPU/CUDA/BF16 non testé, indépendance du corpus réel non démontrée, validation de préentraînement sur un lot fixe, contrôles de similarité incomplets, pas de garantie binaire du lock, pas de prétention à un modèle conversationnel opérationnel. BPE sur échantillon et RNG de lots sur disque distincts du mode RAM.
- Pour poursuivre : installer le profil CPU de référence, lire LEARNING_PATH.md, TRAINING.md, EVALUATION.md, DATA_POLICY.md et ACCEPTANCE.md ; avant toute campagne réelle, définir le corpus légal/indépendant et ses seuils, puis GPU et notation humaine.
