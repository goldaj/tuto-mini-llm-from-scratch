import tempfile
import unittest
from pathlib import Path
try:
    import torch
    import transformers
    import peft
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"Profil PEFT non installé")
class AdapterTests(unittest.TestCase):
    def test_cpu_adapter_fixture_roundtrip(self):
        from pretrained_llm.demo import tiny_fixture
        from pretrained_llm.adaptation import train_adapter,load_adapted,supervised_example
        from pretrained_llm.hf_backend import load_local,HFBackend
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            base=root/"base"
            tiny_fixture(base)
            _,tok=load_local(base)
            row={"user":"Bonjour","assistant":"Salut Assistant !","source":"synthetic-demo"}
            ids,labels=supervised_example(tok,row,32)
            self.assertEqual(len(ids),len(labels))
            self.assertIn(-100,labels)
            self.assertEqual(labels[-1],tok.eos_token_id)
            source=root/"dialogue.jsonl"
            import json
            source.write_text(json.dumps(row)+"\n",encoding="utf-8")
            output=root/"adapter"
            report=train_adapter(base,source,output,steps=2,rank=2,max_length=32)
            self.assertLess(report["trainable"],report["total"])
            model,tok=load_adapted(base,output)
            self.assertIsInstance(HFBackend(model=model,tokenizer=tok).reply([{"role":"user","content":"Bonjour"}],2),str)
