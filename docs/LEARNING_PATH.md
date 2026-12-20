# Parcours guidé — 13 leçons dans PyCharm

Crée l'environnement du [guide d'installation](INSTALLATION.md). Pour une leçon sans arguments : clic droit sur le fichier dans PyCharm, Run. Pour les autres, Run > Edit Configurations > Parameters (les arguments après le nom du fichier) ; Working directory : racine du dépôt. Le terminal PyCharm est une alternative. Leçons 01 à 04 : bibliothèque standard uniquement. PyTorch arrive en 05 ; la leçon 07 est également autonome. Pour répéter les leçons 01 à 03, leurs fichiers de modèles JSON sont remplacés ; utilise `--output` avec un nouveau nom pour garder chaque résultat. Pour les leçons 10 à 12, les sorties existantes sont refusées sauf reprise explicite. Ne passe à la suivante que lorsque tu sais expliquer le résultat. Tu peux reprendre les exercices sans lancer un gros entraînement.

## Leçon 01 — compter
Prérequis : variables, dictionnaires et boucles. Lance `python lecon01.py` ; teste aussi `--prefix "un chat" --seed 7 --length 75`.
Sur « abaab », a est suivi de b deux fois, de a une fois : P(b|a)=2/3. Le programme mémorise les comptages, puis tire le prochain caractère.
Exercice : calcule P(a|b) à la main (réponse : 1), puis compare les amorces « un chat » et « un rat ». Elles partagent la dernière lettre : le modèle ne connaît pas les mots. Lire apprendre(), probabilite(), generer(). Vérifier `python -m unittest discover -s tests -p test_bigram.py -v`.

## Leçon 02 — apprendre des poids
Prérequis : probabilités de la leçon 01. Lance `python lecon02.py --epochs 20 --seed 7`. Avec deux scores identiques, softmax attribue 0,5 à chaque choix ; la perte sur la bonne réponse vaut -ln(0,5) ≈ 0,693. Le gradient change les poids dans le sens opposé à la dérivée de la perte.
Exercice : compare 20 et 200 époques, note perte train et validation séparément. Si seule la première baisse, n'annonce pas un modèle meilleur. [Détails](LECON02.md).

## Leçon 03 — contexte et embeddings
Prérequis : vecteurs et gradient. Lance `python lecon03.py --epochs 3 --context 3 --dim 4 --hidden 16`.
Un token a son vecteur appris ; trois vecteurs de taille 4 donnent 12 valeurs au MLP. Le modèle consulte trois caractères passés au lieu d'un.
Exercice : change context de 1 à 3, conserve la graine et observe les pertes. Explique pourquoi il ne s'agit pas encore d'attention. [Détails](LECON03.md).

## Leçon 04 — comprendre l'attention
Prérequis : vecteurs et softmax. Lance `python lecon04.py`. Q·K produit un score, la softmax normalise les scores autorisés, les valeurs V sont moyennées avec ces poids. Pour la première position, un seul poids vaut 1.
Exercice : modifie le quatrième vecteur ; les lignes précédentes doivent rester identiques. Les zéros à droite matérialisent le masque causal. [Détails](LECON04.md).

## Leçon 05 — entraîner Q, K et V
Installe le profil CPU du [guide](INSTALLATION.md), puis `python lecon05.py`. Les projections deviennent entraînables. Une entrée de forme (1,5,4) produit Q,K,V de forme (1,5,4) chacune.
Exercice : compare `python lecon05.py --steps 1` et `python lecon05.py --steps 50`, avec la même graine. Elle mesure la reconstruction de vecteurs, pas la génération française.

## Leçon 06 — assembler le Transformer
`python lecon06.py`. Embedding + position, attention causale, résidus, normalisation et MLP ; la tête prédit des scores pour les 256 tokens. Avec 3 positions, la sortie a la forme (1,3,256).
Exercice : ajoute `--dim 32 --layers 1` ; calcule l'évolution du nombre de paramètres. Un modèle plus gros n'est pas forcément meilleur si les données manquent.

## Leçon 07 — tokens BPE
`python lecon07.py`. UTF-8 transforme « é » en deux octets (195,169). Les fusions fréquentes produisent de nouveaux tokens.
Exercice : lance `python lecon07.py --merges 0 --text Été` puis avec 64 fusions ; la chaîne doit être identique. Les fusions doivent être apprises uniquement sur train.

## Leçon 08 — lots et accélération
`python lecon08.py`. Si x=[1,2,3], y=[2,3,4], chaque position prédit le token suivant. La taille de lot multiplie le nombre de fenêtres.
Exercice : compare `python lecon08.py --batch-size 2 --target cpu --seed 7` puis la même commande avec `--batch-size 4` ; constate les formes x/y et la perte. Vérifie le périphérique affiché ; ne déduis aucun gain GPU sans mesure.

## Leçon 09 — préparer les données
`python lecon09.py examples/corpus_demo.jsonl`. Chaque document a une provenance, une licence déclarée et une famille. Les familles ne chevauchent pas les partitions.
Exercice : sur une copie du corpus, duplique un texte avec un nouvel identifiant dans la même famille ; le compte dédupliqué ne change pas. Change de famille pour ce doublon, puis essaie un identifiant répété : chaque cas doit être refusé. [Politique](DATA_POLICY.md).

## Leçon 10 — entraîner et reprendre
`python lecon10.py examples/corpus_demo.jsonl --context 128 --dim 16 --layers 1 --steps 10 --metrics run01.jsonl`.
La perte sur un lot fixe donne un signal de validation ; le checkpoint permet de reprendre. Le mode disque borne l'ingestion et l'index.
Exercice : reprends jusqu'à 20 pas avec `python lecon10.py examples/corpus_demo.jsonl --context 128 --dim 16 --layers 1 --steps 20 --resume mini_llm.pt --metrics run02.jsonl`. Compare pertes, pas totaux et empreinte. [Guide](TRAINING.md).

## Leçon 11 — apprendre le style
`python lecon11.py mini_llm.pt examples/dialogues_demo.jsonl --epochs 1`. Les tokens de réponse et de fin sont les cibles ; les mots utilisateur sont masqués.
Exercice : trace le masque de deux petits tours, puis crée un exemple synthétique inédit (sans données privées). [Guide conversation](CONVERSATION.md).

## Leçon 12 — mesurer plutôt que supposer
`python lecon12.py examples/prompts_demo.jsonl mini_llm.pt adapted_mini.pt`. Les réponses anonymisées sont à noter avant ouverture de la clé. Un bon score sur un exemple ne suffit pas.
Exercice : note la pertinence, la fluidité, la cohérence et le style de 0 à 2, puis lance `python score_evaluation.py evaluation.jsonl evaluation.jsonl.key.json` pour comparer les checkpoints. Le seuil de qualité n'est pas applicable à un seul scénario. [Protocole](EVALUATION.md). Le corpus de 100 scénarios n'est destiné qu'à l'évaluation.

## Leçon 13 — discuter
`python lecon13.py adapted_mini.pt`. Le modèle échantillonne des tokens jusqu'à un token de fin ou un maximum. Les tours complets anciens sont évincés de la fenêtre.
Exercice : dis « Bonjour », pose une question, puis /reset et /quit. Les réponses du modèle jouet sont souvent incohérentes : le mécanisme fonctionne, pas nécessairement la langue ou le style.

## Suite
[Parcours approuvé, leçons 14–25 : poids ouverts, adaptation et intégration applicative](PARCOURS_MODELES_PREENTRAINES_14_25.md).
Une fois les 13 leçons comprises, choisir un corpus français licite et des dialogues originaux, définir budget et critères, mesurer CPU/GPU et lancer des campagnes progressives. [Feuille de route conversationnelle](ROADMAP_CONVERSATION.md). Le tutoriel ne fournit pas un modèle conversationnel déjà satisfaisant.
