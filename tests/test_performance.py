import unittest
try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"PyTorch non installé")
class PerformanceTests(unittest.TestCase):
    def test_device_policy(self):
        from mini_llm.batching import resolve_device
        self.assertEqual(resolve_device("cpu"),"cpu")
        if not torch.cuda.is_available():
            with self.assertRaises(ValueError): resolve_device("cuda")
    def test_benchmark_schema(self):
        from benchmark_inference import benchmark
        from mini_llm.model import Model
        from mini_llm.tokenizer import BPE
        tok=BPE()
        model=Model(tok.model_vocab,context=32,dim=8,layers=1,heads=2)
        threads=torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            result=benchmark(model,tok,tokens=3,repeats=2)
            for mode in ("cache","no_cache"):
                runs=result["results"][mode]["samples"]
                self.assertEqual(len(runs),2)
                self.assertTrue(all(x["seconds"]>0 and 0<=x["tokens"]<=3 for x in runs))
        finally:
            torch.set_num_threads(threads)
