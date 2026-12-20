"""Leçon 1 : notre premier modèle de langage, à partir de comptages.

Aucune bibliothèque externe, aucun modèle préentraîné.
Exécution (Windows) : py lecon01.py
"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json
import random

def apprendre(texte: str):
    """Compte les transitions sans lire ni écrire de fichier."""
    if len(texte) < 2:
        raise ValueError("Le corpus doit contenir au moins deux caractères.")
    comptes = defaultdict(Counter)
    for actuel, suivant in zip(texte, texte[1:]):
        comptes[actuel][suivant] += 1
    return comptes

# Chargement explicite et différé pour préserver les fonctions historiques.
transitions = None

def obtenir_transitions():
    global transitions
    if transitions is None:
        dossier = Path(__file__).resolve().parent
        transitions = apprendre((dossier / "corpus.txt").read_text(encoding="utf-8").lower())
    return transitions

# 3. Convertir les comptages en probabilités.
def probabilite(actuel: str, suivant: str) -> float:
    comptes = obtenir_transitions().get(actuel)
    if not comptes:
        return 0.0
    total = sum(comptes.values())
    return comptes[suivant] / total if total else 0.0

# 4. Générer du texte en tirant chaque nouveau caractère selon ces probabilités.
def generer(debut: str, longueur: int = 160, graine: int = 7) -> str:
    if not debut:
        raise ValueError("L'amorce ne doit pas être vide.")
    if longueur < 0:
        raise ValueError("La longueur doit être positive ou nulle.")
    hasard = random.Random(graine)
    resultat = debut
    actuel = debut[-1]  # Notre modèle n'utilise QUE le dernier caractère.

    for _ in range(longueur):
        comptes = obtenir_transitions().get(actuel)
        if not comptes:
            break
        caracteres = list(comptes.keys())
        frequences = list(comptes.values())
        suivant = hasard.choices(caracteres, weights=frequences, k=1)[0]
        resultat += suivant
        actuel = suivant

    return resultat

def main(argv=None):
    dossier = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=dossier / "corpus.txt")
    parser.add_argument("--output", type=Path, default=dossier / "modele_bigram.json")
    parser.add_argument("--prefix", default="le ")
    parser.add_argument("--length", type=int, default=160)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    if args.length < 0 or not args.prefix:
        parser.error("Amorce, longueur ou sortie invalide")
    if args.output.resolve() == args.corpus.resolve() or (args.output.exists() and args.output.samefile(args.corpus)):
        parser.error("Le fichier de sortie doit différer du corpus")
    texte = args.corpus.read_text(encoding="utf-8").lower()
    global transitions
    transitions = apprendre(texte)
    # 5. Sauvegarder ce que le modèle a appris (pas le corpus lui-même).
    modele = {lettre: dict(comptes) for lettre, comptes in transitions.items()}
    args.output.write_text(
        json.dumps(modele, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Corpus : {len(texte)} caractères")
    print(f"Vocabulaire : {len(set(texte))} caractères distincts")
    print(f"P('u' après 'q') : {probabilite('q', 'u'):.1%}")
    print(f"P('a' après 'q') : {probabilite('q', 'a'):.1%}")
    print("\n--- Texte généré ---")
    print(generer(args.prefix, args.length, args.seed))
    print("\n--- Test de la limite du modèle ---")
    print(generer("un chat", 75, args.seed))
    print(generer("un rat", 75, args.seed))
    print("\nModèle sauvegardé dans", args.output)


if __name__ == "__main__":
    main()
