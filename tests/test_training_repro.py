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
    def test_reject_output_inside_disk_store_before_creation(self):
        from mini_llm.training import TrainingConfig, train
        with tempfile.TemporaryDirectory() as d:
            store=Path(d)/"store"
            with self.assertRaisesRegex(ValueError, "hors du dossier"):
                train(TrainingConfig("unused", output=str(store/"manifest.json"), token_store=store))
            self.assertFalse(store.exists())

    def test_exact_disk_resume(self):
        from mini_llm.training import TrainingConfig, train
        corpus=str(Path(__file__).resolve().parents[1]/"examples/corpus_demo.jsonl")
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            kwargs=dict(corpus=corpus, context=16, dim=8, heads=2, layers=1, batch_size=2, target="cpu")
            full, partial, resumed=(str(root/n) for n in ("full.pt","partial.pt","resume.pt"))
            threads=torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                train(TrainingConfig(**kwargs,steps=3,output=full,token_store=root/"full"))
                train(TrainingConfig(**kwargs,steps=1,output=partial,token_store=root/"part"))
                train(TrainingConfig(**kwargs,steps=3,output=resumed,resume=partial,token_store=root/"resume"))
                a,b=(torch.load(p,map_location="cpu",weights_only=True) for p in (full,resumed))
                self.assertEqual(a["manifest"],b["manifest"])
                for name in a["weights"]:
                    torch.testing.assert_close(a["weights"][name], b["weights"][name], rtol=0, atol=0)
            finally:
                torch.set_num_threads(threads)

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
