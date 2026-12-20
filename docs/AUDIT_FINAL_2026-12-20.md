# Dernière passe de contrôle — 20 décembre 2026

Périmètre : contenu pédagogique des treize leçons, scripts, tests, recettes, liens internes, guides et protections des fichiers. Base : c4809c7d8a2cdae09c68098c915d7e25997b17c5 (CI CPU verte le 19 décembre). Le propriétaire a validé le niveau de proposition de contenu ; aucun ajout de leçon ni changement d'objectif.

| Point contrôlé | Correction ciblée |
| --- | --- |
| 01–03 | Refuser une sortie identique au corpus, y compris via un alias de fichier ; conserver la réécriture normale des exports JSON pour répéter les exercices. |
| 08 | Graine PyTorch et RNG fixées ; paramètres taille de lot, contexte, appareil, graine et affichage des formes. |
| 09 | Exercice de déduplication clarifié (copie du corpus, même famille ; conflit entre familles refusé). |
| 10 | Refuser checkpoint/journal dans le magasin de tokens et journal existant avant préparation ; contrôler les fenêtres train/validation avant le premier pas. Numéro de pas console aligné sur le journal. Nouveau test de reprise CPU exacte sur disque. |
| 12 | Refuser les copies strictement identiques d'un checkpoint et enregistrer les SHA-256 ; valider structure de clé et égalité de prompt/historique/famille des candidats appariés. Test du CLI de notation avec un fixture fictif (pas de notes de qualité). |
| Guides | Commandes de reprise explicites, exercice d'évaluation, exceptions de dépendances, lien historique réparé et précision de la feuille de route (intégration applicative hors des 13 leçons). |

## Vérifications

- Local : Python 3.12.16 sans PyTorch ; 58 tests découverts, 47 réussis, 11 ignorés faute de PyTorch ; recette 01–04 verte. Compilation et vérification des liens Markdown relatifs. 
- Exécuter/contrôler la CI CPU sur la révision de cette passe : recette 13 leçons sous Windows et Linux et nouveaux tests, notamment reprise disque. Les preuves seront aussi consignées dans la description de la PR #4. 
- Pas d'évolution du format des poids ; les clés d'évaluation issues de l'audit précédent restent acceptées si correctement appariées. Les nouvelles clés comprennent l'empreinte du checkpoint ; elle identifie le fichier, pas l'identité des poids. 
- Limites hors du présent audit : GPU/CUDA/BF16 non testés, absence de campagne humaine et de corpus français de production indépendant ; le tutoriel est pédagogique. Pas de fusion automatique.

Pour le prochain agent : partir du parcours LEARNING_PATH.md et des guides TRAINING.md/EVALUATION.md. Les anciennes preuves de CI ne certifient pas un nouveau commit. Aucune nouvelle expérience longue ne fait partie de cette passe.
