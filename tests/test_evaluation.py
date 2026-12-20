from pathlib import Path
import unittest
import json
import subprocess
import sys
import tempfile
from mini_llm.evaluation import score, jsonl, validate_prompts, diagnostics, response_digest, prompt_ids
from mini_llm.tokenizer import BPE

class EvaluationTests(unittest.TestCase):
    def test_scenarios(self):
        rows=validate_prompts(jsonl(Path(__file__).resolve().parents[1]/"examples/evaluation_scenarios.jsonl"))
        self.assertEqual(len(rows),100)
        self.assertEqual(len({r["id"] for r in rows}),100)
        self.assertEqual(len({r["family"] for r in rows}),10)
    def test_score_requires_complete_ratings(self):
        key=[dict(id="0-0",checkpoint="a",scenario="0",family="demo"),dict(id="0-1",checkpoint="b",scenario="0",family="demo")]
        rows=[dict(id=x["id"],user="Bonjour",answer="Salut",pertinence=2,fluidite=2,coherence=2,style=2) for x in key]
        for item,row in zip(key,rows):
            item["digest"]=response_digest(row)
        self.assertFalse(score(rows,key)["human_scores"]["a"]["threshold_met"])
        self.assertTrue(score(rows,key,min_scenarios=1)["human_scores"]["a"]["threshold_met"])
        rows[0]["answer"]="Autre réponse"
        with self.assertRaisesRegex(ValueError,"modifié"): score(rows,key)
        rows[0]["answer"]="Salut"
        with self.assertRaisesRegex(ValueError,"Deux candidats"): score(rows[:1],key[:1])
        rows[0]["style"]=None
        with self.assertRaises(ValueError): score(rows,key)
    def test_score_rejects_mismatched_prompts_and_invalid_key(self):
        rows = [dict(id=str(i), user=u, answer="Test", pertinence=2, fluidite=2, coherence=2, style=2)
                for i,u in enumerate(("Bonjour", "Bonsoir"))]
        key = [dict(id=row["id"], checkpoint=str(i), scenario="same", family="demo",
                    digest=response_digest(row)) for i,row in enumerate(rows)]
        with self.assertRaisesRegex(ValueError, "même prompt"):
            score(rows,key)
        rows[1]["user"] = rows[0]["user"]
        key[1]["digest"] = response_digest(rows[1])
        key[1]["family"] = "other"
        with self.assertRaisesRegex(ValueError, "même famille"):
            score(rows,key)
        del key[1]["scenario"]
        with self.assertRaisesRegex(ValueError, "Clé"):
            score(rows,key)

    def test_scoring_cli_with_synthetic_fixture(self):
        # Notes artificielles de test seulement ; aucune réponse générée ni note humaine.
        rows = [dict(id=str(i), user="Test", answer="Test", pertinence=1, fluidite=2, coherence=1, style=2)
                for i in range(2)]
        key = [dict(id=row["id"], checkpoint=str(i), scenario="fixture", family="test",
                    digest=response_digest(row)) for i,row in enumerate(rows)]
        with tempfile.TemporaryDirectory() as tmp:
            ratings, secret = Path(tmp)/"ratings.jsonl", Path(tmp)/"key.json"
            ratings.write_text("\n".join(map(json.dumps,rows)),encoding="utf-8")
            secret.write_text(json.dumps(key),encoding="utf-8")
            script = Path(__file__).resolve().parents[1]/"score_evaluation.py"
            result = subprocess.run([sys.executable,str(script),str(ratings),str(secret)],
                                    capture_output=True,text=True,encoding="utf-8",check=True)
            data = json.loads(result.stdout)
            self.assertEqual(data["scenarios"],1)
            self.assertEqual(data["human_scores"]["0"]["means"]["fluidite"],2)
            self.assertFalse(data["human_scores"]["0"]["threshold_met"])

    def test_multiturn_and_context(self):
        rows=validate_prompts(jsonl(Path(__file__).resolve().parents[1]/"examples/evaluation_scenarios.jsonl"))
        multi=[r for r in rows if r.get("history")]
        self.assertEqual(len(multi),10)
        tok=BPE()
        ids=prompt_ids(tok,multi[0],128)
        self.assertEqual(ids.count(tok.user_token),2)
        self.assertIn(tok.end_token,ids)
        with self.assertRaisesRegex(ValueError,"trop long"): prompt_ids(tok,multi[0],2)
        with self.assertRaises(ValueError): validate_prompts([multi[0],multi[0]])
    def test_diagnostics(self):
        self.assertTrue(diagnostics("")["empty"])
        self.assertEqual(diagnostics("a a")["repeated_word_fraction"],0.5)
