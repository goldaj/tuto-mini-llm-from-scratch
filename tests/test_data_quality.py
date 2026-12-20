import json
from pathlib import Path
import tempfile
import unittest
from mini_llm.corpus import load, split, summary, validate_record
from mini_llm.disk_corpus import ingest, documents

def doc(i, **kwargs):
    return dict(id=str(i), text=f"Texte {i}", family=str(i), source="original", license="CC0-1.0") | kwargs

class QualityTests(unittest.TestCase):
    def test_license_and_provenance(self):
        for row in (doc(1,license="unknown"),doc(1,source=""),[]):
            with self.assertRaises(ValueError):
                validate_record(row)
    def test_exact_duplicates_and_family_partitions(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/"corpus"
            rows=[doc(i) for i in range(10)]+[doc(10,text="  TEXTE 1 ",family="1")]
            source.write_text("\n".join(map(json.dumps,rows)),encoding="utf-8")
            accepted=load(source)
            self.assertEqual(len(accepted),10)
            self.assertEqual(sum(p["documents"] for p in summary(split(accepted)).values()),10)
            ingest(source,root/"db")
            sets=[set(i for i,_ in documents(root/"db",p)) for p in ("train","validation","test")]
            self.assertEqual(set.union(*sets),{str(i) for i in range(10)})
            self.assertEqual(sets,[{d["id"] for d in group} for group in split(accepted)])
    def test_conflicting_families_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); source=root/"corpus"
            source.write_text("\n".join(map(json.dumps,[doc(1),doc(2,text=" TEXTE 1 ")])),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"familles"): load(source)
            with self.assertRaisesRegex(ValueError,"familles"): ingest(source,root/"db")
    def test_duplicate_ids_rejected_even_for_duplicate_text(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/"corpus";row=json.dumps(doc(1))
            source.write_text(row+"\n"+row,encoding="utf-8")
            with self.assertRaises(ValueError): load(source)
            with self.assertRaises(ValueError): ingest(source,root/"db")
