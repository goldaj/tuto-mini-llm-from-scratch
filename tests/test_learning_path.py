import re
from pathlib import Path
import unittest

class LearningPathTests(unittest.TestCase):
    def test_all_lessons_present(self):
        root=Path(__file__).resolve().parents[1]
        guide=(root/"docs/LEARNING_PATH.md").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^## Leçon (\d\d)",guide,re.M),[f"{i:02}" for i in range(1,14)])
        self.assertEqual(guide.count("Exercice :"),13)
        for i in range(1,14):
            self.assertTrue((root/f"lecon{i:02}.py").is_file())
