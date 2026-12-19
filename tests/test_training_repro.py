import json
from pathlib import Path
import tempfile
import unittest
try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"PyTorch non installé")
class TrainingReproTests(unittest.TestCase):
    def test_exact_cpu_resume_and_metrics(self):
        if torch.cuda.is_available():
            self.skipTest("Test de référence CPU")
        from mini_llm.training import TrainingConfig, train
        corpus=str(Path(__file__).resolve().parents[1]/"examples/corpus_demo.jsonl")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            kwargs=dict(corpus=corpus, context=16, dim=8, heads=2, layers=1, batch_size=2)
            full, partial, resumed=(str(root/n) for n in ("full.pt","partial.pt","resume.pt"))
            metrics=root/"metrics.jsonl"
            threads=torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                train(TrainingConfig(**kwargs,steps=3,output=full,metrics=metrics))
                train(TrainingConfig(**kwargs,steps=1,output=partial))
                train(TrainingConfig(**kwargs,steps=3,output=resumed,resume=partial))
                a,b=(torch.load(p,map_location="cpu",weights_only=True) for p in (full,resumed))
                for name in a["weights"]:
                    torch.testing.assert_close(a["weights"][name], b["weights"][name], rtol=0, atol=0)
                data=[json.loads(line) for line in metrics.read_text().splitlines()]
                self.assertEqual(data[0]["event"],"config")
                self.assertEqual([x for x in data if x["event"]=="metrics"][-1]["step"],3)
                self.assertGreater(data[-1]["tokens_per_second"],0)
                with self.assertRaisesRegex(ValueError,"incompatible"):
                    train(TrainingConfig(**(kwargs|dict(batch_size=3)),steps=3,output=str(root/"bad.pt"),resume=partial))
            finally:
                torch.set_num_threads(threads)
