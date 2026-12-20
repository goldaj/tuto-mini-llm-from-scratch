# Du premier bigramme au mini cerveau conversationnel

Objectif : apprendre depuis zéro dans PyCharm et entraîner un modèle français à poids initialisés aléatoirement, capable de conversations courtes cohérentes et d'un style configurable. Pas de promesse d'équivalence avec un grand modèle généraliste.

| Leçon | Sujet | Résultat observable |
|---|---|---|
| 01–03 | Bigramme, gradient, embeddings et MLP | Génération de caractères et mesure de perte |
| 04 | Attention causale | Poids visibles et test anti-fuite |
| 05 | Projections Q/K/V | Attention entraînable et gradients vérifiés |
| 06 | Transformer minimal | Embeddings de position, bloc résiduel, normalisation, MLP, prédiction suivante |
| 07 | Tokenisation BPE | Encoder/décoder le français sans perte |
| 08 | PyTorch, lots et GPU | Même principe, choix CPU/GPU (accélération à mesurer) |
| 09 | Corpus français licite | Déduplication, splits par familles, manifeste des licences |
| 10 | Préentraînement depuis zéro | Checkpoints, métriques JSONL et reprise |
| 11 | Dialogues et personnalité | Format utilisateur/assistant, perte sur réponses |
| 12 | Évaluation conversationnelle | Cohérence, style, pertinence, fluidité et diagnostics |
| 13 | Chat local | Historique borné en mémoire et échantillonnage |
| 14–25 | Extension poids ouverts et personnalisation | [Parcours modèles préentraînés](PARCOURS_MODELES_PREENTRAINES_14_25.md) : import, LoRA, mémoire, quantification et interface interchangeable |

Chaque leçon : prérequis, explication intuitive, calcul manuel, script exécutable, exercice, tests et limites. Les premières leçons restent sans dépendances ; PyTorch est introduit explicitement lorsque les calculs deviennent trop coûteux.

## Échelle expérimentale
Commencer par 1–5 millions de paramètres pour valider la chaîne ; essayer ensuite 20–100 millions selon le matériel et les données. Ces tailles sont des pistes, pas des garanties de qualité. Un modèle de 100 M peut rester médiocre en français. Mesurer le débit avant de choisir le budget. La personnalité seule ne remplace pas la compétence linguistique.

## Critères de réussite
Préparer au moins 100 dialogues de test inédits, séparés par familles de scénarios : salutations, reformulations, questions simples, continuité sur plusieurs tours, réactions émotionnelles ordinaires et refus d'inventer. Noter à l'aveugle de 0 à 2 la pertinence, la fluidité, la cohérence et le style. Comparer à une référence statistique puis aux checkpoints précédents. Définir les seuils avec le propriétaire avant de consulter le test final. Ne pas publier de conversations personnelles ni de données sans droits.

Le corpus de personnalité sera distinct du corpus général. Les réponses synthétiques autorisées et originales peuvent servir d'exemples, mais doivent être relues et leur provenance documentée. Aucun modèle préentraîné n’est requis pour les leçons 01–13 ; les leçons 14–25 expliquent leur réutilisation volontaire. La mémoire et les outils externes sont des extensions facultatives, non des preuves de qualité intrinsèque.
