# Contexte ChatGPT pour Mini LLM from Scratch

**Initialisé le 2026-10-24. Couverture : partielle, sauf les sources originales référencées explicitement.** Codex doit lire ce fichier après `AGENTS.md` et avant toute reprise du projet. Une mémoire reconstruite n'est pas la totalité du chat.

## Projet confirmé par le dépôt
- Dépôt : `goldaj/tuto-mini-llm-from-scratch`.
- Objet : POC pédagogique de modèle de langage construit de zéro : leçon 01 bigramme de caractères, corpus français, transitions statistiques, génération et export JSON.
- Contraintes : Travailler dans PyCharm et non VS Code. Procéder par étapes courtes et compréhensibles, répondre aux interruptions puis redonner la suite utile sous la réponse. Ne pas présenter le bigramme comme un Transformer ou un LLM avancé.
- Validation : `python lecon01.py` (Python 3.10+, bibliothèque standard).

## Échanges attestés ou sources à lire

2026-10-13 — Utilisateur (verbatim connu) : « Non. On va utiliser pyCharm. Parce que c'est ce que j'ai l'habitude d'utiliser. »

2026-10-13 — Utilisateur (verbatim connu) : « Je vais souvent faire des commentaires sur le milieu de ta réponse. Il faudra que tu me répondes et que tu me remettes tout le reste de ta réponse au-dessous, afin que je n'ai pas à scroller et recoller les morceaux moi-même. »

Réponse de l'assistant : texte exact indisponible ici.

2026-10-24 — Utilisateur (verbatim, heure non vérifiable) : « je te demande de lire mes repo git où tu es le dernier utilisateur, de rajouter un AGENTS.md pertinent s'il n'y en a pas. Mais en plus, tu rajoutera un document repérable par codex (peut être le référencer dans le AGENTS.md justement ?) où tu mets l'intégralité de nos échanges liés à ce projet. Mes questions, tes réponses (de sorte à les différencier) et les horodatages si tu les as. »

## Limites de couverture, fidélité et mise à jour
- Les passages marqués `verbatim` sont des extraits exacts disponibles dans le contexte ; les résumés ne doivent **jamais** être cités comme du dialogue mot pour mot. Aucune réponse complète de l'assistant n'a été inventée.
- Pour obtenir l'intégralité des questions, réponses et horodatages : intégrer un export authentique des conversations pertinentes ; conserver l'ordre et le rôle des messages, et expurger avant publication les éléments sensibles et hors projet.
- En intervention future, ajouter en bas les nouveaux dialogues sourcés et les décisions vérifiées, sans effacer les entrées précédentes. Ce journal et `AGENTS.md` sont versionnés dans Git.

## 2026-10-24 — Revue parallèle (heure inconnue)

**Utilisateur (verbatim, extrait)** : « Tu vas refaire la même chose sur TOUT mon repo git. Tu vas commencer par les projets les plus gros, regarder ce que tu peux faire dessus et le faire sur ta branch ».

**Assistant (résumé reconstruit)** : correction de l'accès à un caractère absent (évite de modifier le vocabulaire appris pendant une requête), refus d'une longueur négative, nouveaux tests pédagogiques et CI. Branche `chatgpt/review-20261024`; aucune modification de `main`.

**Validation** : résultats de CI à vérifier, aucun test exécuté localement via le connecteur GitHub. Confiance élevée pour le correctif ciblé ; ne pas confondre prototype statistique bigramme et LLM entraîné. Codex doit vérifier le diff avant fusion.

## 2026-10-29 : leçon 02

Utilisateur (verbatim de ce fil) : « Je ne te demande pas de créer une tâche planifiée qui continue chaque jour. Je te demande de continuer maintenant en boucle et de ne pas t'arrêter sur juste 3 améliorations alors qu'il y a plus de 40 repo et plusieurs améliorations possibles par repo ».

Assistant (résumé non verbatim) : progression des dépôts GitHub immédiatement ; choix de faire évoluer mini-llm-from-scratch avec une leçon 02 calculant softmax, pertes d'entraînement/validation, perplexité et gradients sur une vraie matrice entraînable, plus tests. Le projet initial leçon 01 demeure inchangé. Se référer à docs/LECON02.md. Le corpus public de démonstration n'est pas un texte littéraire privé.

## Intervention 2026-10-29 — leçon 03 (résumé non verbatim)

- Utilisateur : a demandé de continuer les évolutions GitHub en chaîne, d'annoncer les éléments terminés et de documenter systématiquement les reprises.
- Après examen des PR et branches : PR parent #2 ouverte, CI confirmée en succès, branche `feat/lesson02-trainable-softmax-20261029` ; ne pas toucher à `main`.
- Implémentation sur `feat/lesson03-context-embeddings-20261029` : `lecon03.py` (MLP d'embeddings, contexte causal 3, tanh, descente de gradient), 5 tests scientifiques et fonctionnels, CI étendue, documentation pédagogique.
- Validation **non encore certifiée** : les tests sont présents mais l'exécution de la suite complète et les métriques réelles de la leçon 03 doivent être contrôlées via GitHub Actions ou Python/PyCharm. Aucun nombre de performance n'a été établi comme résultat de cette intervention. Corpus jouet très court, aucun résultat généralisable.
- Codex doit reprendre l'analyse de robustesse multi-seeds et la leçon 04 sans transformer les résultats jouets en revendications de performance d'un LLM. Aucun modèle préentraîné et aucun corpus personnel ajouté.

## 2026-12-19 — Nouvelle cible pédagogique (18:41 Europe/Paris)
Utilisateur (résumé non verbatim) : poursuivre le tutoriel depuis son niveau débutant jusqu'à un modèle autonome capable de répondre avec une personnalité configurable, sans viser des capacités d’analyse avancées.
Assistant (résumé non verbatim) : branche historique de la leçon 04 (PR #4) depuis main, leçon 04 attention causale, cinq tests, documentation et parcours en 14 leçons. Tests non exécutés lors de cette intervention ; aucune fusion automatique. Aucun corpus privé publié.

## 2026-12-19 — suite des leçons
Utilisateur (résumé non verbatim) : avancer jusqu'à la leçon 13 et rechercher un résultat satisfaisant. Assistant : scripts 05–13, guide pratique, corpus jouet, dialogues et tests ajoutés à la PR #4. PyTorch introduit dès 05. Exécution et qualité restent à valider.

## Audit complémentaire — 2026-12-19
Utilisateur : poursuivre sans validation intermédiaire. Assistant : multi-head SDPA, contrôles de configuration, tokens de rôle et de fin, échantillonnage pondéré, sauvegarde atomique et corrections du chat. Tests et CI non vérifiés.

## Suite audit — 2026-12-19
Ajout de la reprise du préentraînement avec états RNG/optimiseur, empreinte et manifeste du corpus ; distinction des checkpoints d’affinage, historique des tokens générés sans réencodage, CI Windows/Linux avec reprise et chat. Exécution non confirmée.

## Audit complémentaire des bases
Leçons 02–03 : séparation sans doublons normalisés, ratio borné, gradient global exact, validation des cibles et BOS explicite. Empreinte du corpus calculée par blocs. Tests non confirmés.

## Validation CI
Run 50520952911 : Linux succès complet ; Windows échec uniquement au chat (UnicodeEncodeError cp1252). Correction : mode UTF-8 CI et gestion des caractères non représentables dans stdout. Version directe PyTorch fixée à 2.6.0 pour reproductibilité ; dépendances transitives non verrouillées. Nouvelle CI à vérifier.

## Cache KV
Implémentation par couche, génération incrémentale, reconstruction après saturation du contexte absolu, test de parité des logits. Documentation ajoutée. Pas de benchmark ni de validation CI de cette révision.

## Stockage tokenisé
Ajout de token_store.py, tests de frontières et option --token-store pour les lots sur disque. Préparation BPE toujours en mémoire ; exécution CI non confirmée.

## Régression leçon 01
CI 50521674386 : deux tests historiques lisaient directement transitions avant son initialisation différée. Correction des tests pour utiliser obtenir_transitions(). Ajout du smoke stockage disque et désactivation du fail-fast entre OS. Nouvelle CI à vérifier.

## Étape 3 — environnement reproductible
Étape 2 validée par le propriétaire. Profil CPU verrouillé, Python 3.12.10, venv vierge, pip check, guide PyCharm. CI 50523518789 : échec de setup-python sur Ubuntu 26.04 ; runners fixés à Ubuntu 24.04 et Windows 2025. Vérifier la CI du commit b4799c5e748feea77f9eb36d6f67ac9f978380cb ou d'une révision ultérieure. Le propriétaire demande de pousser et documenter toutes les modifications. Ne pas passer à l'étape 4 sans validation explicite.

## Étape 3 — validation technique (2026-12-19)
Utilisateur (verbatim) : « reprends et continue » ; demande précédente de pousser proprement et documenter pour le prochain agent.
Assistant (résumé non verbatim) : CI https://github.com/goldaj/tuto-mini-llm-from-scratch/actions/runs/50525193924 (révision 7cc3cf8f55c7b271a4a2275ad258e87ac4aa81d1) : succès sur Ubuntu 24.04 et Windows Server 2025, Python 3.12.10, installation neuve des dix paquets verrouillés, pip check sans conflit, compilation des 13 leçons, 32/32 tests sur chaque OS, préentraînement, reprise, stockage disque, affinage, évaluation et chat réussis.
Étape 3 soumise à validation du propriétaire ; prochaine étape corpus massifs, uniquement après accord. Voir FINALIZATION_PLAN.md pour les limites et la reprise.

## 2026-12-19 — finalisation complète
Utilisateur (verbatim) : « Ok vas-y, commence maintenant et ne t'arrête pas avant d'avoir terminé les 11 étapes. Pense bien à tester, documenter et push à chaque étape. »
Étapes 4 à 11 autorisées, chacune avec tests, documentation et commit. Étape 4 : nouveau mode de corpus disque borné (voir FINALIZATION_PLAN.md).

### Preuves de finalisation et passation
Les huit jalons de développement ont été commités séparément. Les stages 4–8 ont chacun une CI verte Windows/Linux. Le .gitignore excluait le corpus de scénarios des stages 9–11 : correction dédiée, CI consolidée 50546742733 verte sur les deux OS, révision 38f2ce4cf5f80bd004f6e24454ce445c85305a2f, 48 tests/OS et 13 leçons exécutées. L'utilisateur a demandé de ne pas s'arrêter entre les étapes. Voir les liens de preuve dans FINALIZATION_PLAN.md, les guides LEARNING_PATH.md et ACCEPTANCE.md. Les limites GPU et qualité humaine restent ouvertes. Pas de fusion automatique.

## 2026-12-19 — audit transversal
- Utilisateur, verbatim : « Fait un audit de tout le tuto, liste moi ce qui doit être corrigé. Puis corrige directement »
- Assistant, résumé reconstruit, non verbatim : audit des treize leçons, correction directe des défauts de calcul, données, évaluation, checkpoints, apprentissage et documentation sur la PR #4 ; rapport `AUDIT_TUTORIEL_2026-12-19.md`. Aucun entraînement de qualité ni fusion autorisés.

## 2026-12-20 — dernière passe
- Utilisateur, verbatim : « parfait ça sera un qualité de proposition de contenu suffisante. Maintenant refait juste une passe d'audit pour être sûr que tout soit nickel »
- Assistant, résumé reconstruit, non verbatim : dernière revue du tutoriel sans ajouter de leçon ; corrections ciblées, tests et rapport `AUDIT_FINAL_2026-12-20.md`. Conserver la PR #4 en brouillon.

## 2026-12-20 — extension modèles préentraînés
Utilisateur, verbatim : « Ok je valide les 25 leçons. Commence à développer les leçons 14 à 25 une à une, en conservant les 13 premières (en adaptant ce qui doit l'être, s'il y a lieu de le faire). Comme avant, pense à tout tester, documenter et push sur git à chaque étape. »
La deuxième partie adapte un modèle à poids ouverts, sans abandonner la première. Voir PARCOURS_MODELES_PREENTRAINES_14_25.md. Pas de fusion automatique, de téléchargement massif ni de dépense GPU implicitement autorisés.

Extension 14–25 réalisée en douze commits séparés, avec recettes historiques et modèles préentraînés validées CPU. Voir VALIDATION_14_25.md. Pas de téléchargement de plusieurs Go, de GPU loué ni de modification d’un dépôt applicatif externe.

## 2026-12-20 — autorisation d’intégration sur main
Utilisateur, verbatim : « tu peux envoyer tout ça sur la branche principale. Et documente tout proprement pour le prochain agent »
Cette autorisation concerne la PR #4 et les 25 leçons déjà réalisées. Elle remplace la consigne historique de maintien en brouillon pour cette seule PR. La passation de référence est désormais [PASSATION_MAIN.md](PASSATION_MAIN.md). Vérifier sur GitHub la fusion effective, son SHA et les contrôles du dernier commit sur main ; les prochaines PR restent soumises à autorisation.

## 2026-12-20 — neutralité du tutoriel
Utilisateur (résumé non verbatim, anonymisé sur demande) : retirer toutes les références à un projet applicatif particulier ; le tutoriel doit rester générique et peut illustrer un harness ou un AI VTuber. Autorisation explicite de fusion sur main après validation des tests. Les noms et les références historiques spécifiques ont été neutralisés dans ce document, sans réécriture de l’historique Git. Voir [RENOMMAGE_GENERIQUE.md](RENOMMAGE_GENERIQUE.md).

## 2026-12-26 — Vérifier hors ligne la notation et les contrôles de corpus

Date de séance, heures individuelles non disponibles. Résumés limités à ce dépôt, hors échanges privés, identifiants et sorties brutes.

- **Utilisateur** (résumé) — Vérifier l’existant, avancer dépôt par dépôt, tester la parité et documenter la reprise. Étendre ensuite la passe et fusionner les intégrations contrôlées.
- **Assistant** (résumé) — Neuf tests natifs et deux comparaisons sur trois fichiers de référence réussis, avec 19 cas de notation et 20 de corpus. Les leçons et workflows restent inchangés. [Protocole, limites et retour arrière](../PROJECT_TOOLKIT.md).
- **Utilisateur** (résumé) — Autorise les tests automatiques CPU existants sur exemples synthétiques pour cette intégration. Aucune campagne, donnée réelle ou inférence distante.

## 27 décembre 2026 · Licence du projet

Résumé des échanges disponibles sur la licence de ce dépôt. Heures individuelles indisponibles. Les informations privées et les échanges hors sujet sont exclus.

- **Utilisateur** — Demande une licence très permissive pour partager ses créations et évoque MIT.
- **Assistant** — Compare MIT et 0BSD et précise la différence sur la conservation des mentions.
- **Utilisateur** — Retient MIT avec conservation du copyright et de la licence.
- **Assistant** — Ajoute la licence et précise dans le README la portée de l’autorisation et les droits des tiers.
