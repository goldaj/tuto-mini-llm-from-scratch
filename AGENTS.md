# AGENTS.md — Mini LLM from Scratch

## État courant — intégration des 25 leçons (2026-12-20)

**Commencer par [la passation](docs/PASSATION_MAIN.md)**. Les deux parcours (01–13 et 14–25) sont développés et validés sur CPU ; le propriétaire a explicitement autorisé la fusion de la PR #4 sur `main`. Pour toute nouvelle intervention, partir de `main` après vérification de la fusion et de sa CI. Les mentions historiques de branches empilées, de brouillon ou de jalons en attente plus bas ne décrivent pas l’état courant. Toute nouvelle fusion nécessite une autorisation distincte.

## Périmètre et neutralité du tutoriel
- Le dépôt est un tutoriel générique. Aucun nom de projet applicatif privé dans le code, les chemins, les exemples, les tests, les workflows ou la documentation. Un assistant, un harness (couche d’orchestration) ou un AI VTuber peut illustrer une intégration sans dépendance à un produit particulier.
- Voir [la note de migration](docs/RENOMMAGE_GENERIQUE.md) pour les noms de fichiers et artefacts.

## Avant de travailler
1. Lire `README.md` et les documents techniques pertinents, puis **`docs/CHATGPT_PROJECT_HISTORY.md`** pour les demandes, décisions et lacunes du contexte.
2. POC pédagogique de modèle de langage construit de zéro : leçon 01 bigramme de caractères, corpus français, transitions statistiques, génération et export JSON.
3. Travailler dans PyCharm et non VS Code. Procéder par étapes courtes et compréhensibles, répondre aux interruptions puis redonner la suite utile sous la réponse. Ne pas présenter le bigramme comme un Transformer ou un LLM avancé.

## Exécution et vérification
- `python lecon01.py` (Python 3.10+, bibliothèque standard).
- Utiliser de petites modifications contrôlables. Ne pas écraser ni supprimer des fichiers ou anciennes versions sans demande explicite.
- Distinguer hypothèses, code présent, essais effectivement exécutés et éléments encore à valider.

## Passation à Codex et archivage permanent
- **Document de référence de la conversation :** `docs/CHATGPT_PROJECT_HISTORY.md` ; il peut être incomplet et le dit explicitement.
- Après chaque intervention, mettre à jour ce document si une décision, une contrainte, une étape ou un nouveau contexte pertinent change. Référencer les nouveaux messages de l'utilisateur et de l'assistant lorsque leur texte exact est accessible et compatible avec la neutralité du tutoriel ; sinon indiquer explicitement résumé non verbatim / anonymisé.
- Format : date ISO et fuseau si connus, rôle `Utilisateur` ou `Assistant`, mention `verbatim` seulement pour un texte exact. Sinon `résumé reconstruit, non verbatim`. Ne pas inventer d'heure ni de citation.
- Si l'historique intégral n'est pas disponible, le signaler et demander un export réel plutôt que fabriquer une transcription. Préserver les exports existants sans les réécrire.
- Exclure secrets, identifiants, données personnelles et contenus non destinés à la publication. Le niveau de visibilité de ce dépôt s'applique aussi aux documents ajoutés.

## Leçon 02 (2026-10-29)

`lecon02.py` ajoute un vrai modèle bigramme linéaire avec gradient et softmax, évaluation par lignes tenues à l'écart et génération. Lire `docs/LECON02.md`, tester `python -m unittest discover -s tests -v` et garder le chemin pédagogique PyCharm. Ne pas appeler ce modèle un Transformer et ne pas retirer `lecon01.py`. Préserver le caractère hors ligne et la confidentialité des corpus.

## Leçon 03 — contexte causal et embeddings (2026-10-29)

- Branche empilée `feat/lesson03-context-embeddings-20261029`, base `feat/lesson02-trainable-softmax-20261029` (PR #2). Ne pas fusionner indépendamment avant le parent.
- `lecon03.py` : vrai MLP de caractères, embeddings, contexte 3 (1–5), tanh et rétropropagation explicite, NLL validation et références unigramme/bigramme lissés sur les mêmes exemples.
- Lire `docs/LECON03.md`. Les cinq tests `tests/test_lecon03.py` contrôlent notamment les gradients par différences finies et l'absence de tokens futurs.
- Tests : `python -m unittest discover -s tests -v` puis `python lecon03.py --epochs 3 --length 10 --output /tmp/modele_context_mlp.json`. Sur Windows, choisir un chemin de sortie sous un répertoire temporaire.
- Aucun réseau, aucun jeu de données privé, aucune API externe. Pas d'attention ni de Transformer : ne pas présenter ce MLP pédagogique comme un LLM moderne.
- Le corpus jouet comporte 15 lignes ; les mesures de NLL, perplexité et gain face aux baselines **restent à exécuter et contrôler**. Aucune statistique de validation n'est certifiée pour cette branche, même sur un split unique.
- Réviser les états CI/PR avant toute intégration ; passage à la leçon 04 : attention causale, évaluation multi-seed et tests anti-fuite.


## Socle commun des agents

Lorsque le référentiel privé du propriétaire est accessible via un accès autorisé ou une installation locale, charger ses instructions et les skills pertinents à une révision approuvée. Les règles locales, autorisations, branches et validations restent prioritaires. Signaler les accès manquants et ne pas publier de contenu privé. Cette intégration ne constitue pas une autorisation de déploiement, d'opération financière ou d'expérimentation.


## GOLD-R&D — cadre scientifique commun

Utiliser research-protocol, benchmarking et statistical-analysis pour les futures campagnes autorisées ; conserver les séparations de corpus, témoins et objectifs pédagogiques.
Les règles scientifiques locales priment ; signaler tout accès indisponible au référentiel privé. Cette intégration documentaire n'autorise aucune nouvelle expérience.

## Objectif conversationnel (2026-12-19)
Lire `docs/ROADMAP_CONVERSATION.md` et `docs/LECON04.md`. Conserver les étapes débutant PyCharm et les poids initialisés de zéro. Leçon 04 : attention causale démonstrative, sans entraînement ; tests dans `tests/test_lecon04.py`. Ne pas promettre une qualité conversationnelle avant évaluation. Ne pas publier de dialogues privés.

## Reprise du plan de finalisation
Le propriétaire a validé l'étape 3 et autorisé les étapes 4 à 11 en chaîne, une à une, sans approbation intermédiaire. Lire `docs/FINALIZATION_PLAN.md` et les preuves de validation ; tester, corriger, documenter et pousser chaque étape sur la PR #4. Ne pas fusionner automatiquement. GPU et qualité conversationnelle doivent rester explicitement non validés tant que les preuves manquent.

**État de reprise :** les 11 étapes de développement sont traitées et la recette CPU consolidée est verte (run 50546742733, commit 38f2ce4cf5f80bd004f6e24454ce445c85305a2f). Pour un prochain agent : partir de FINALIZATION_PLAN.md et ACCEPTANCE.md, ne pas refaire les jalons déjà validés ; avant une vraie campagne d’adaptation, définir un corpus licite et indépendant, évaluer les sorties avec une grille humaine et tester CUDA/BF16 sur matériel cible. La PR reste en brouillon.

## Audit transversal du tutoriel (2026-12-19)
Lire `docs/AUDIT_TUTORIEL_2026-12-19.md` pour les défauts, corrections, changements de compatibilité et contrôles. Les nouvelles clés d'évaluation contiennent une empreinte par réponse ; les scénarios multitours sont explicitement encodés. Les anciens checkpoints RAM peuvent nécessiter un nouveau préentraînement pour la reprise. Vérifier la CI du dernier commit, jamais seulement les anciens runs.

## Dernière passe de contrôle (2026-12-20)
Le propriétaire a validé le niveau de proposition de contenu des 13 leçons. Lire `docs/AUDIT_FINAL_2026-12-20.md` et les preuves CI de la PR #4. Préserver la progression, les données synthétiques, les protections de fichiers et les tests de reprise CPU RAM/disque. L’extension 14–25 est hors du périmètre de cet audit historique.

## Extension modèles préentraînés (14–25)
Le propriétaire a validé les 25 leçons. Préserver 01–13 et développer 14–25 en commits séparés, tester et pousser chaque leçon. Lire `docs/PARCOURS_MODELES_PREENTRAINES_14_25.md`. Distinguer tests légers et tests à poids réels ; ne jamais versionner poids ou dialogues privés. PR #4 reste brouillon.

Les 12 leçons supplémentaires sont développées et validées sur fixtures CPU. Consulter `docs/VALIDATION_14_25.md` pour les commits, preuves CI, limites et ordre de reprise ; les vrais poids et l’intégration à une application externe ne sont pas encore validés.

## Contrôle facultatif · Vérifier hors ligne la notation et les contrôles de corpus

Lire [le journal](docs/CHATGPT_PROJECT_HISTORY.md) et [le guide de reproduction](PROJECT_TOOLKIT.md). Conserver le témoin local autonome et vérifier la parité avant de modifier la révision du toolkit.
