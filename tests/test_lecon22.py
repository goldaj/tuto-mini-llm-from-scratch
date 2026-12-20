import unittest
from mini_llm.evaluation import CRITERIA,response_digest
from pretrained_llm.assessment import paired_report

class AssessmentTests(unittest.TestCase):
    def test_paired_gate_and_regression(self):
        rows=[dict(id=str(n),user="Test",answer="Fixture",**dict.fromkeys(CRITERIA,n+1)) for n in range(2)]
        key=[dict(id=row["id"],checkpoint=label,scenario="one",family="fixture",digest=response_digest(row))
             for row,label in zip(rows,("base","adapted"))]
        self.assertFalse(paired_report(rows,key,"base","adapted")["review_gate"])
        self.assertTrue(paired_report(rows,key,"base","adapted",1)["review_gate"])
        rows[1]["style"]=0
        self.assertFalse(paired_report(rows,key,"base","adapted",1)["review_gate"])
