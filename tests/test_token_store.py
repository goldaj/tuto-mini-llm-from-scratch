import random
import tempfile
import unittest
from pathlib import Path
from token_store import WindowStore, write_store

class TestStore(unittest.TestCase):
    def test_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"store"
            write_store(path, [[1,2,3],[],[8,9,10,11]])
            store=WindowStore(path,2)
            rows=store.sample(100,random.Random(7))
            self.assertEqual({tuple(row) for row in rows},
                             {(1,2,3),(8,9,10),(9,10,11)})
    def test_short(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"store"
            write_store(path, [[1]])
            with self.assertRaises(ValueError):
                WindowStore(path,2)
