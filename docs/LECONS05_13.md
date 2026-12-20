# Leçons 05 à 13 — parcours pratique

Dans PyCharm, utilise un environnement Python 3.12.10 (profil CPU de référence). Dans le terminal du projet : `python -m pip install -r requirements-cpu.lock.txt`. PyTorch arrive dès la leçon 05 pour éviter de cacher le mécanisme sous des centaines de lignes de dérivées. Aucun poids préentraîné.

## 05 — Attention entraînable
Lance lecon05.py. Une projection linéaire transforme chaque vecteur en trois vecteurs Q, K, V. Le gradient automatique calcule les dérivées de la perte ; AdamW ajuste les paramètres. L'exercice reconstruit des vecteurs, pas du texte. Compare `python lecon05.py --steps 1` et `python lecon05.py --steps 50` : les pertes initiale et finale sont affichées. Les positions seront introduites en 06.

## 06 — Transformer
Lance lecon06.py. Un embedding associe un vecteur à chaque token ; un second encode sa position. Chaque bloc ajoute le résultat de l'attention puis d'un réseau dense à son entrée. La normalisation stabilise les activations. La tête produit un score par token. Compare `python lecon06.py --dim 32 --layers 1` et les paramètres par défaut. Leçon 05 : une tête par défaut ; leçon 06 : quatre têtes par défaut. Chaque tête traite un sous-espace des vecteurs.

## 07 — BPE
Lance lecon07.py. UTF-8 transforme le texte en octets. BPE fusionne les paires fréquentes en nouveaux tokens. Compare `python lecon07.py --merges 0 --text Été` et `--merges 64 --text Été` ; vérifie le décodage. Le vocabulaire est appris uniquement sur le train.

## 08 — Lots et GPU
Lance lecon08.py. Une fenêtre de tokens est décalée d'un cran pour construire la cible. Un lot regroupe plusieurs fenêtres. La perte d'entropie croisée pénalise les prédictions incorrectes. Observe le périphérique détecté. Compare `python lecon08.py --batch-size 2 --target cpu --seed 7` et le lot 4 ; le modèle et les fenêtres ont une graine fixée. Le CPU fonctionne aussi.

## 09 — Corpus
Lance `python lecon09.py examples/corpus_demo.jsonl`. Chaque ligne est un document JSON avec provenance, licence et famille. Les doublons exacts normalisés au sein d'une famille sont retirés ; un conflit entre familles est refusé. Les mêmes familles sont affectées aux mêmes partitions en RAM et sur disque. La licence déclarée doit être vérifiée humainement ; ce script ne détecte pas les paraphrases ni tous les doublons. Ne pas utiliser les données de test pour entraîner.

## 10 — Préentraînement
`python lecon10.py examples/corpus_demo.jsonl --context 128 --steps 100`
Le réseau apprend à prédire le prochain token à partir de poids aléatoires. La validation utilise un lot fixe échantillonné, pas l'intégralité du corpus. Compare les pertes, augmente les étapes et observe le surapprentissage. Le checkpoint contient architecture, tokenizer, poids, état de l'optimiseur et RNG.

## 11 — Personnalité
`python lecon11.py mini_llm.pt examples/dialogues_demo.jsonl`
Les tokens du prompt ne contribuent pas directement à la perte ; seuls ceux de la réponse sont des cibles. Le modèle apprend des exemples de formulation. Les tokens réservés utilisateur, assistant et fin sont distincts du BPE et partagés avec le chat et l'évaluation. Les anciens checkpoints doivent être régénérés (format 3). Les dialogues doivent tenir dans le contexte ; le programme refuse les exemples trop longs. Un petit corpus ne suffit pas pour acquérir le français.

## 12 — Évaluation
`python lecon12.py examples/prompts_demo.jsonl mini_llm.pt adapted_mini.pt`
Noter chaque réponse de 0 à 2 sur pertinence, fluidité, cohérence et style avant d'ouvrir la clé. Le fichier de démonstration vérifie le processus, pas la qualité. Une campagne complète utilise evaluation_scenarios.jsonl, dont dix conversations à deux tours. Préparer au moins 100 scénarios indépendants pour une véritable campagne. L'échantillonnage reste stochastique.

## 13 — Chat
`python lecon13.py adapted_mini.pt`
Écris une question. /reset efface le contexte, /quit quitte. La fenêtre glissante oublie les anciens tokens. Un token de fin dédié termine la réponse ; les retours à la ligne restent possibles. Le modèle n'a ni mémoire persistante ni accès Internet. Les sorties du modèle jouet seront probablement incohérentes : c'est normal avec ce corpus minuscule.

## État
Scripts de référence et exemples pédagogiques ; pas de résultats d'entraînement certifiés. Vérifier les tests, puis augmenter corpus et capacité avant toute revendication de qualité conversationnelle.

## Bonnes pratiques après audit
Les checkpoints sont versionnés et réservés aux fichiers locaux de confiance. La sauvegarde du préentraînement est atomique ; elle conserve l'état de l’optimiseur et les graines. Le chat conserve des identifiants de tokens plutôt que de décoder puis réencoder une fenêtre UTF-8 potentiellement tronquée. L’évaluation fixe une graine par scénario. Le mode mémoire est pédagogique ; le mode disque borne le chargement et l'apprentissage BPE par échantillon.

## Reprendre un entraînement
Utilise les mêmes paramètres et le même corpus, puis ajoute `--resume mini_llm.pt --steps 200` (nombre total de pas). `--save-every 20` règle la fréquence des sauvegardes. Le checkpoint contient les états de l’optimiseur et des générateurs aléatoires, l’empreinte du corpus et les identifiants des splits. Une reprise bit à bit n’est pas garantie entre versions ou matériels ; elle doit être testée. Les checkpoints d’affinage ne peuvent pas servir à reprendre le préentraînement.

## Précision et contrôle des données
Le mode par défaut FP32 reste la référence. `--precision bf16` utilise autocast sur GPU CUDA compatible, sans conversion permanente des poids. Comparer débit, mémoire et perte avant adoption. `--audit-overlap` refuse les partitions dont les documents ont une similarité Jaccard élevée ; coût quadratique, réservé aux petits corpus. Le corpus synthétique de démonstration est répétitif et peut être refusé : ne pas le présenter comme corpus scientifique indépendant.

## Cache KV (leçon 13)
Les clés et valeurs des tokens passés sont conservées par couche. Le premier appel traite le prompt ; les suivants ne traitent qu'un token. Le test compare les logits au calcul complet. Avec les positions absolues apprises, un glissement de fenêtre impose de reconstruire le cache ; cette version ne promet donc pas un gain après saturation du contexte. `use_cache=False` fournit une référence pour mesurer le débit. Les concaténations allouent encore de nouveaux tenseurs ; un cache préalloué est une optimisation ultérieure.

## Stockage des tokens sur disque
`--token-store cache_tokens` crée un nouveau dossier et stocke les tokens uint32 sur disque. Le lot lit uniquement les fenêtres nécessaires, sans franchir les frontières des documents. SQLite conserve le corpus et les index de fenêtres. La préparation limite les lignes à 1 Mio et apprend le BPE sur un préfixe train de 64 Kio ; en RAM, le BPE voit tout le train. Les mêmes familles sont affectées aux mêmes partitions, mais les tokenizers et trajectoires d'entraînement peuvent différer. Pour reprendre, utiliser un nouveau dossier ; ne pas versionner les caches. Voir FINALIZATION_PLAN.md.

## Mesurer le débit
`python benchmark_inference.py adapted_mini.pt --tokens 32 --repeats 5` compare le débit médian avec et sans cache, après échauffement, avec graines identiques. `--device cuda` synchronise le GPU avant et après mesure. Une fin de réponse précoce peut réduire le nombre de tokens : le débit mesure les tokens effectivement produits. Ne pas déduire une accélération sans exécution réelle.

## Architecture réutilisable
À partir de la leçon 05, les scripts importent les composants dans `mini_llm/`. Lire `attention.py`, `model.py` et `tokenizer.py` avec les leçons correspondantes : le code n'a pas disparu, il est séparé de la démonstration. `checkpoint.py` centralise les sauvegardes atomiques et `generation.py` ne dépend d'aucune interface. Les imports historiques restent disponibles.

Voir [Installation reproductible](INSTALLATION.md) pour le profil CPU de référence et le profil GPU séparé.

Parcours guidé : [LEARNING_PATH.md](LEARNING_PATH.md). Voir [TRAINING.md](TRAINING.md) pour les métriques et [CONVERSATION.md](CONVERSATION.md) pour les dialogues multitours.
