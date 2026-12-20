"""Corpus et fenêtres sur disque; RAM bornée par document, échantillon BPE et lot."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import struct
from .corpus import normalized, validate_record, family_rank
from .tokenizer import BPE

MAX_LINE = 1024 * 1024
BPE_BYTES = 64 * 1024


def connect(path):
    con = sqlite3.connect(path)
    con.execute("PRAGMA cache_size=-2048")
    con.execute("PRAGMA temp_store=FILE")
    return con


def ingest(source, db, seed=7, max_line=MAX_LINE):
    """Importer un JSONL borné par ligne; déduplication et familles sur SQLite."""
    with closing(connect(db)) as con, con, open(source, "rb") as stream:
        con.executescript("""
        CREATE TABLE docs(id TEXT PRIMARY KEY, family TEXT NOT NULL, digest TEXT UNIQUE,
                          text TEXT NOT NULL, license TEXT NOT NULL, source TEXT NOT NULL);
        CREATE TABLE ids(id TEXT PRIMARY KEY);
        CREATE TABLE families(family TEXT PRIMARY KEY, rank TEXT NOT NULL, part TEXT);
        """)
        while raw := stream.readline(max_line + 1):
            if len(raw) > max_line:
                raise ValueError("Ligne JSONL trop longue")
            d = validate_record(json.loads(raw.decode("utf-8")))
            digest = hashlib.sha256(normalized(d["text"]).encode()).hexdigest()
            try:
                con.execute("INSERT INTO ids VALUES (?)", (d["id"],))
            except sqlite3.IntegrityError as exc:
                raise ValueError("Identifiant dupliqué") from exc
            existing = con.execute("SELECT family FROM docs WHERE digest=?", (digest,)).fetchone()
            if existing and existing[0] != d["family"]:
                raise ValueError("Même document dans plusieurs familles : corriger la provenance")
            con.execute("INSERT OR IGNORE INTO docs VALUES (?,?,?,?,?,?)",
                        (d["id"], d["family"], digest, d["text"], d["license"], d["source"]))
            if con.execute("SELECT id FROM docs WHERE id=?", (d["id"],)).fetchone():
                rank = family_rank(d["family"], seed)
                con.execute("INSERT OR IGNORE INTO families VALUES (?,?,NULL)", (d["family"], rank))
        count = con.execute("SELECT count(*) FROM families").fetchone()[0]
        if count < 3:
            raise ValueError("Au moins trois familles")
        n = max(1, count // 10)
        con.execute("UPDATE families SET part='train'")
        con.execute("UPDATE families SET part='validation' WHERE family IN "
                    "(SELECT family FROM families ORDER BY rank,family LIMIT ?)", (n,))
        con.execute("UPDATE families SET part='test' WHERE family IN "
                    "(SELECT family FROM families ORDER BY rank,family LIMIT ? OFFSET ?)", (n,n))
        con.execute("CREATE INDEX docs_family ON docs(family)")
        con.execute("CREATE INDEX families_part ON families(part)")


def documents(db, part):
    with closing(connect(db)) as con:
        yield from con.execute("SELECT docs.id,docs.text FROM docs JOIN families USING(family) "
                               "WHERE part=? ORDER BY docs.rowid", (part,))


def prepare(source, directory, context, seed=7, sample_bytes=BPE_BYTES):
    """Apprendre les fusions sur un préfixe train borné, puis encoder par document."""
    if sample_bytes <= 0:
        raise ValueError("Budget BPE positif requis")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    db = directory / "corpus.sqlite"
    ingest(source, db, seed)
    sample, remaining = [], sample_bytes
    for _, text in documents(db, "train"):
        raw = text.encode("utf-8")[:remaining]
        sample.append(raw.decode("utf-8", errors="ignore"))
        remaining -= len(raw)
        if remaining <= 0:
            break
    tok = BPE().fit(sample)
    manifest = {}
    for part in ("train", "validation", "test"):
        digest = hashlib.sha256()
        def encoded():
            for ident, text in documents(db, part):
                digest.update(json.dumps(ident, ensure_ascii=False).encode() + b"\n")
                yield tok.encode(text)
        if part != "test":
            DiskWindowStore.write(directory / part, encoded(), context)
        else:
            for ident, _ in documents(db, part):
                digest.update(json.dumps(ident, ensure_ascii=False).encode() + b"\n")
        manifest[part] = digest.hexdigest()
    with closing(connect(db)) as con:
        counts = {}
        for part in ("train", "validation", "test"):
            counts[part] = dict(con.execute("SELECT license,count(*) FROM docs JOIN families USING(family) "
                                           "WHERE part=? GROUP BY license", (part,)).fetchall())
        dropped = con.execute("SELECT (SELECT count(*) FROM ids)-(SELECT count(*) FROM docs)").fetchone()[0]
    (directory / "quality.json").write_text(json.dumps({"licenses_by_split": counts,
        "duplicates_removed": dropped, "rights_verified": False}, indent=2), encoding="utf-8")
    (directory / "manifest.json").write_text(json.dumps({"splits": manifest, "pairs": tok.pairs,
        "context": context, "seed": seed, "sample_bytes": sample_bytes}), encoding="utf-8")
    return tok, DiskWindowStore(directory/"train", context), DiskWindowStore(directory/"validation", context), manifest


class DiskWindowStore:
    """Index des fenêtres en SQLite, tokens uint32, échantillonnage uniforme."""
    def __init__(self, path, context):
        self.path, self.context = Path(path), context
        meta = json.loads((self.path / "meta.json").read_text(encoding="utf-8"))
        self.total = meta["windows"]
        if context <= 0 or context != meta["context"] or self.total <= 0:
            raise ValueError("Contexte invalide ou aucune fenêtre")
        if (self.path/"tokens.bin").stat().st_size != meta["tokens"] * 4:
            raise ValueError("Magasin tronqué")

    @staticmethod
    def write(path, docs, context):
        if context <= 0:
            raise ValueError("Contexte positif requis")
        path.mkdir()
        offset = total = 0
        with closing(connect(path/"windows.sqlite")) as con, con, (path/"tokens.bin").open("wb") as stream:
            con.execute("CREATE TABLE windows(start INTEGER PRIMARY KEY, offset INTEGER)")
            for ids in docs:
                if len(ids) > context:
                    con.execute("INSERT INTO windows VALUES (?,?)", (total, offset))
                    total += len(ids) - context
                stream.write(struct.pack("<" + "I"*len(ids), *ids))
                offset += len(ids)
        (path/"meta.json").write_text(json.dumps(dict(context=context,windows=total,tokens=offset)), encoding="utf-8")

    def sample(self, size, rng: random.Random):
        if size <= 0:
            raise ValueError("Lot positif requis")
        rows = []
        with closing(connect(self.path/"windows.sqlite")) as con, (self.path/"tokens.bin").open("rb") as stream:
            for _ in range(size):
                n = rng.randrange(self.total)
                start, offset = con.execute("SELECT start,offset FROM windows WHERE start<=? "
                                            "ORDER BY start DESC LIMIT 1", (n,)).fetchone()
                stream.seek(4*(offset+n-start))
                rows.append(list(struct.unpack("<"+"I"*(self.context+1), stream.read(4*(self.context+1)))))
        return rows
