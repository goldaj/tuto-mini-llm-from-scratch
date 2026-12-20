import tempfile
import unittest
from pathlib import Path
from pretrained_llm.comparison import evaluate,write_evaluation
from mini_llm.evaluation import score,CRITERIA

class Fake:
    def reply(self,messages,max_tokens): return "Réponse test"

class CompareTests(unittest.TestCase):
    def test_blind_pairing(self):
        prompts=[dict(id="a",family="test",user="Bonjour")]
        rows,key=evaluate(prompts,[("a","one",Fake()),("b","two",Fake())],system="Test")
        self.assertTrue(all(row[c] is None for row in rows for c in CRITERIA))
        for row in rows:
            row.update(dict.fromkeys(CRITERIA,1))
        self.assertEqual(score(rows,key)["scenarios"],1)
        with tempfile.TemporaryDirectory() as d:
            output=Path(d)/"eval.jsonl"
            write_evaluation(output,rows,key)
            self.assertTrue(output.exists())
            with self.assertRaises(ValueError): write_evaluation(output,rows,key)
    def test_duplicate_candidate(self):
        with self.assertRaises(ValueError):
            evaluate([dict(id="a",family="t",user="x")],[("a","one",Fake()),("b","one",Fake())])

try:
    import torch
    import transformers
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"Profil modèles préentraînés non installé")
class LocalBackendTests(unittest.TestCase):
    def test_tiny_local_generation(self):
        from pretrained_llm.demo import tiny_fixture
        from pretrained_llm.hf_backend import HFBackend
        with tempfile.TemporaryDirectory() as d:
            tiny_fixture(d)
            result=HFBackend(d).reply([{"role":"user","content":"Bonjour"}],2)
            self.assertIsInstance(result,str)
