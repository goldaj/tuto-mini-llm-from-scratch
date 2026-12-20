import json
from pathlib import Path
import random
import tempfile
import unittest
from mini_llm.disk_corpus import DiskWindowStore, documents, ingest, prepare

class DiskCorpusTests(unittest.TestCase):
    def test_windows_match_reference(self):
        with tempfile.TemporaryDirectory() as d:
            location = Path(d)/"store"
            DiskWindowStore.write(location, iter([[1,2,3],[],[8,9,10,11]]), 2)
            store = DiskWindowStore(location, 2)
            self.assertEqual({tuple(x) for x in store.sample(100, random.Random(7))},
                             {(1,2,3),(8,9,10),(9,10,11)})
    def test_ingest_and_prepare(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root/"corpus.jsonl"
            rows = [dict(id=str(i), family=str(i), source="test", license="CC0-1.0",
                         text=f"Document {i} : "+chr(65+i)*40) for i in range(10)]
            source.write_text("\n".join(map(json.dumps,rows)), encoding="utf-8")
            tok, train, val, manifest = prepare(source, root/"store", 2, sample_bytes=32)
            parts = [set(i for i,_ in documents(root/"store"/"corpus.sqlite",p))
                     for p in ("train","validation","test")]
            self.assertEqual(sum(map(len,parts)),len(rows))
            self.assertEqual(len(set.union(*parts)),len(rows))
            self.assertEqual(len(manifest),3)
            self.assertEqual(len(train.sample(2,random.Random(2))),2)
            self.assertEqual(tok.decode(tok.encode("été")),"été")
            self.assertGreater(val.total,0)
    def test_reject_oversized_record(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/"big"
            source.write_bytes(b"x"*100)
            with self.assertRaisesRegex(ValueError,"trop longue"):
                ingest(source, Path(d)/"db",max_line=10)
