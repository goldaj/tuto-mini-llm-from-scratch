# Deuxième partie : du modèle jouet à Jade

Les leçons 01–13 restent le parcours de construction de zéro, autonome. Les leçons 14–25 forment une extension distincte : poids ouverts, architecture compatible, personnalisation, évaluation et déploiement local. Le modèle mini n'est pas écrasé par le modèle importé. Aucun téléchargement massif, GPU loué ou corpus personnel sans décision explicite. Les tests de démonstration ne certifient pas la qualité conversationnelle.

## Leçon 14 — comprendre les modèles préentraînés
Lancer `python lecon14.py --bits 4`, puis avec `--bits 16`. À l'issue de la leçon 13, nous possédons un modèle initialisé et entraîné nous-mêmes. Un checkpoint tiers est lié à son architecture, à ses dimensions, à son tokenizer et à son vocabulaire : on ne transpose pas ses poids arbitrairement. Un fichier de 1,7 milliard de paramètres à quatre bits représente 0,85 Go bruts ; RAM réelle, cache KV et vitesse restent à mesurer.
Exercice : calculer la taille brute du modèle 3B en 16 et 4 bits. Comparer les résultats (6 et 1,5 Go).
Sources : [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B), [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Les licences des modèles sélectionnés sont Apache-2.0 ; vérifier celles de chaque artefact importé et les conditions du corpus avant redistribution. Qwen3 sera le premier candidat d'architecture enseignée, non un vainqueur présumé de l'évaluation.

## Progression
14 catalogue et estimation ; 15 import ; 16 parité d'architecture ; 17 comparaison ; 18 personnalité ; 19 corpus professeur ; 20 LoRA manuel ; 21 affinage PEFT ; 22 évaluation ; 23 mémoire ; 24 compression ; 25 intégration.

## Leçon 15 — importer un checkpoint
Installer les dépendances directes du second parcours après le profil CPU : `python -m pip install -r requirements-jade.txt`, puis `python -m pip check`. Le profil GPU est séparé. Aucun modèle réel n'est requis pour les tests.
D'abord lire la fiche du candidat. Si le téléchargement de plusieurs Go est acceptable : `python lecon15.py download Qwen/Qwen3-1.7B jade-artifacts/qwen17`. Le programme résout la référence en révision immuable, contrôle la licence déclarée, conserve les fichiers nécessaires au modèle et génère un manifeste SHA-256. Pour reproduire exactement, repasser le hash avec `--revision`. Le chargement ultérieur est local, sans exécution de code distant ni pickle. Une empreinte détecte une modification ultérieure, pas l'authenticité d'un éditeur.
Exercice : `python lecon15.py verify jade-artifacts/qwen17`. Lire les tailles, le tokenizer et config.json ; ne pas éditer les originaux. Les tests emploient des fichiers factices et vérifient la détection d'altération sans réseau.
Référence : [téléchargement Hub](https://huggingface.co/docs/huggingface_hub/v0.33.4/en/guides/download).

## Leçon 16 — architecture compatible et parité
`python lecon16.py` crée un Qwen3 miniature aléatoire (pas un modèle capable de discuter). Lire les poids : embeddings, RMSNorm, Q/K/V et GQA, rotation RoPE, attention causale, SwiGLU, résidus et tête. `jade_llm/qwen_reference.py` calcule ces opérations directement. Vérifier les logits de référence et ceux de Transformers à tolérance numérique. Ce n'est pas le Transformer 06 : les poids exigent la bonne architecture.
Exercice : changer le dernier token de la séquence et vérifier que les logits précédents restent identiques. Option `python lecon16.py --model jade-artifacts/qwen17` : parité sur un vrai modèle Qwen3 dense, FP32 CPU ; la RAM nécessaire peut dépasser plusieurs Go, ne pas lancer si le poste est trop limité. La référence ne supporte ni RoPE étendu ni fenêtre glissante ni autres architectures. Pour SmolLM3, l'implémentation officielle sera utilisée.
Référence : [Qwen3 dans Transformers 4.53.3](https://huggingface.co/docs/transformers/v4.53.3/model_doc/qwen3). La CI Jade installe le profil avancé et vérifie la parité sur le modèle miniature, sans réseau vers le Hub ni téléchargement de poids.

## Leçon 17 — comparer plutôt que supposer
`python lecon17.py examples/evaluation_scenarios.jsonl qwen=jade-artifacts/qwen17 smol=jade-artifacts/smol3 --output jade-runs/comparaison.jsonl` (créer jade-runs, télécharger les deux candidats via 15). Le backend HF charge exclusivement les fichiers locaux vérifiés. Un candidat est traité après l'autre pour limiter la RAM ; génération gloutonne, mode non-raisonnement demandé et budget de tokens commun. Pas de décision sur des diagnostics automatiques : les réponses mélangées restent à noter.
Exercice : noter à l'aveugle puis utiliser `python score_evaluation.py jade-runs/comparaison.jsonl jade-runs/comparaison.jsonl.key.json` ; comparer selon pertinence, style, fluidité et cohérence. Le mode glouton est un protocole de comparaison, pas le seul mode de conversation.

## Leçon 18 — personnalité explicite
`python lecon18.py --message "Bonjour Jade !"` affiche les messages système et utilisateur. Le profil de démonstration `examples/jade_personality.json` est une proposition modifiable, pas une transcription privée ni une validation du style final.
Exercice : créer une copie du profil, changer uniquement le niveau de concision, puis comparer les messages. Si un modèle est disponible, `python lecon18.py --model jade-artifacts/qwen17 --message "J'ai envie de discuter"`. Comparer au même modèle sans persona (17). Ne pas entraîner tant que les instructions suffisent. Les poids restent inchangés.

## Leçon 19 — corpus avec une IA professeur
Préparer des demandes d'entraînement séparées de l'évaluation. Exemple : `python lecon19.py propose examples/jade_teacher_prompts.jsonl jade-artifacts/qwen17 --output jade-runs/propositions.jsonl`. Ce professeur peut être un autre modèle local plus puissant, choisi et téléchargé volontairement. Les propositions restent non approuvées ; le programme ne simule jamais une validation humaine.
Exercice : relire chaque ligne, corriger assistant si nécessaire, renseigner reviewer_note et approved=true uniquement pour les exemples acceptés. Compiler via `python lecon19.py compile jade-runs/propositions.jsonl --output jade-runs/dialogues.jsonl`. Le contrôle rejette les familles et prompts identiques au test ; paraphrases et indépendance réelle exigent une relecture. Vérifier droits d'usage des sorties du professeur et ne pas lui communiquer de données privées. Les quatre exemples synthétiques de `examples/jade_training_demo.jsonl` servent uniquement à apprendre la mécanique sans professeur ni corpus privé.

## Leçon 20 — LoRA de zéro
`python lecon20.py` : une couche linéaire gelée W reçoit la correction (alpha/r) B A. A est initialisée aléatoirement et B à zéro, donc la sortie initiale reste identique. Pour 8 entrées, 6 sorties et rang 2, on entraîne 28 coefficients au lieu de tous les 48 poids (et six biais). L'exercice apprend une perturbation synthétique de rang 1 : pas du langage.
Exercice : comparer 1, 10 et 100 pas avec la même graine puis constater que W reste identique et que la fusion donne le même résultat à tolérance numérique. Lire les paramètres réellement appris dans l'expérience.

## Leçon 21 — adapter le modèle préentraîné
`python lecon21.py jade-artifacts/qwen17 examples/jade_training_demo.jsonl --output jade-artifacts/adapter-demo --steps 10 --rank 4 --target cpu`. Attention : réel modèle 1,7B et CPU peuvent être lents ; mesurer la RAM avant de lancer, interrompre si nécessaire. Pour un vrai corpus préférer les réponses relues de 19. Les tokens du prompt et de l'historique sont masqués dans les cibles ; seule la réponse finalisée et son EOS sont appris. Le code fige les poids de base via PEFT, journalise la perte d'entraînement et stocke uniquement l'adaptateur plus ses empreintes.
Exercice : compter les paramètres entraînables et totaux, comparer le modèle non adapté et adapté sur les scénarios indépendants. La perte train ne suffit pas pour décider. Option avancée `--target cuda --qlora` nécessite un environnement GPU compatible (installer une version de bitsandbytes adaptée, ex. 0.46.1, et tester séparément). Elle est prévue mais non certifiée par CI CPU ; aucune location de GPU n'est automatique. Les tests entraînent et rechargent un adaptateur véritable sur une fixture Qwen3 miniature aléatoire.
