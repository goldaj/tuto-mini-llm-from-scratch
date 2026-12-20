import tempfile
from pathlib import Path
import unittest
from pretrained_llm.artifacts import verify, write_manifest

class ArtifactTests(unittest.TestCase):
    def test_digest_and_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("config.json","tokenizer_config.json","model.safetensors"):
                (root/name).write_bytes(b"fixture")
            manifest = write_manifest(root,"fixture", "a"*40)
            self.assertEqual(verify(root),manifest)
            (root/"model.safetensors").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"manifeste"):
                verify(root)
    def test_reject_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                write_manifest(directory,"fixture", "a"*40)
