from pathlib import Path
import unittest
from mini_llm.evaluation import score, jsonl, validate_prompts, diagnostics

class EvaluationTests(unittest.TestCase):
    def test_scenarios(self):
        rows=validate_prompts(jsonl(Path(__file__).resolve().parents[1]/"examples/evaluation_scenarios.jsonl"))
        self.assertEqual(len(rows),100)
        self.assertEqual(len({r["id"] for r in rows}),100)
        self.assertEqual(len({r["family"] for r in rows}),10)
    def test_score_requires_complete_ratings(self):
        key=[dict(id="0-0",checkpoint="a",scenario="0"),dict(id="0-1",checkpoint="b",scenario="0")]
        rows=[dict(id=x["id"],pertinence=2,fluidite=2,coherence=2,style=2) for x in key]
        self.assertFalse(score(rows,key)["human_scores"]["a"]["threshold_met"])
        self.assertTrue(score(rows,key,min_scenarios=1)["human_scores"]["a"]["threshold_met"])
        rows[0]["style"]=None
        with self.assertRaises(ValueError): score(rows,key)
    def test_diagnostics(self):
        self.assertTrue(diagnostics("")["empty"])
        self.assertEqual(diagnostics("a a")["repeated_word_fraction"],0.5)
