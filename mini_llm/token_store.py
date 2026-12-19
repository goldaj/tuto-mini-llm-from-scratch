"""Stockage pédagogique sur disque : une fenêtre ne traverse jamais un document."""
from __future__ import annotations

import bisect
import json
import random
import struct
from pathlib import Path
from typing import Iterable


def write_store(directory: Path, documents: Iterable[list[int]]) -> None:
    """Créer un nouveau magasin ; le manifeste est publié en dernier."""
    directory.mkdir(parents=True, exist_ok=False)
    offsets = [0]
    with (directory / "tokens.bin").open("wb") as stream:
        for document in documents:
            for token in document:
                if not 0 <= token < 2**32:
                    raise ValueError("Token hors uint32")
                stream.write(struct.pack("<I", token))
            offsets.append(offsets[-1] + len(document))
    (directory / "index.json").write_text(
        json.dumps({"version": 1, "offsets": offsets}), encoding="utf-8"
    )


class WindowStore:
    """Index en RAM, tokens sur disque ; accès aléatoire par fenêtre."""
    def __init__(self, directory: Path, context: int):
        if context <= 0:
            raise ValueError("Contexte positif requis")
        meta = json.loads((directory / "index.json").read_text(encoding="utf-8"))
        self.offsets = meta["offsets"]
        self.path = directory / "tokens.bin"
        if (meta["version"] != 1 or not self.offsets or self.offsets[0] != 0
                or any(type(x) is not int or x < 0 for x in self.offsets)
                or any(a > b for a,b in zip(self.offsets,self.offsets[1:]))
                or self.path.stat().st_size != self.offsets[-1]*4):
            raise ValueError("Magasin invalide")
        self.context = context
        self.cumulative = [0]
        for a,b in zip(self.offsets,self.offsets[1:]):
            self.cumulative.append(self.cumulative[-1]+max(0,b-a-context))
        if not self.cumulative[-1]:
            raise ValueError("Aucune fenêtre disponible")

    def sample(self, size: int, rng: random.Random) -> list[list[int]]:
        if size <= 0:
            raise ValueError("Taille de lot positive requise")
        rows = []
        with self.path.open("rb") as stream:
            for _ in range(size):
                n = rng.randrange(self.cumulative[-1])
                doc = bisect.bisect_right(self.cumulative,n)-1
                offset = self.offsets[doc]+n-self.cumulative[doc]
                stream.seek(offset*4)
                rows.append(list(struct.unpack("<"+"I"*(self.context+1),
                                               stream.read(4*(self.context+1)))))
        return rows
