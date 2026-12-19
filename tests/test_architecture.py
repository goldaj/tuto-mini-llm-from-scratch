import unittest
import tempfile
from pathlib import Path
from mini_llm.tokenizer import BPE

class ArchitectureTests(unittest.TestCase):
    def test_tokenizer_compatibility(self):
        from lecon07 import BPE as LessonBPE
        self.assertIs(BPE, LessonBPE)

try:
    import torch
except ImportError:
    torch = None

@unittest.skipIf(torch is None, "PyTorch non installé")
class TorchArchitectureTests(unittest.TestCase):
    def test_legacy_imports(self):
        from mini_llm.model import Model
        from lecon06 import Model as LessonModel
        from mini_llm.generation import generate_ids
        from lecon13 import generate_ids as lesson_generate
        self.assertIs(Model, LessonModel)
        self.assertIs(generate_ids, lesson_generate)

    def test_checkpoint_roundtrip(self):
        from mini_llm.model import Model
        from mini_llm.checkpoint import save_checkpoint, load_model
        tok = BPE()
        config = dict(vocab=tok.model_vocab, context=8, dim=8, layers=1, heads=2)
        model = Model(**config)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.pt"
            save_checkpoint(dict(format_version=3, stage="pretrain", config=config, pairs=tok.pairs,
                                 weights=model.state_dict()), path)
            restored, _, _ = load_model(path)
            ids = torch.tensor([[1,2]])
            torch.testing.assert_close(model(ids), restored(ids))
            self.assertEqual(list(Path(tmp).iterdir()), [path])
            save_checkpoint(dict(format_version=3, stage="pretrain", config=config, pairs=[(1,2)], weights=model.state_dict()), path)
            with self.assertRaisesRegex(ValueError,"tokenizer"): load_model(path)

    def test_training_api(self):
        from mini_llm.training import TrainingConfig, train
        from mini_llm.dialogue import fine_tune
        self.assertTrue(callable(train))
        self.assertTrue(callable(fine_tune))
        with self.assertRaises(ValueError):
            train(TrainingConfig("unused", steps=0))
