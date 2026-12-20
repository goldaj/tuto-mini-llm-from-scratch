import unittest
from pretrained_llm.persona import load_profile
from pretrained_llm.teacher import propose,compile_reviewed,separate

class Teacher:
    def reply(self,messages,max_tokens): return "Réponse fictive."

class TeacherTests(unittest.TestCase):
    def test_explicit_review_and_separation(self):
        train=[dict(id="1",family="train",user="Un message")]
        test=[dict(id="2",family="test",user="Autre message")]
        rows=propose(train,test,Teacher(),load_profile(),"fixture")
        self.assertFalse(rows[0]["approved"])
        with self.assertRaises(ValueError): compile_reviewed(rows,test)
        rows[0].update(approved=True,reviewer_note="fixture de test")
        self.assertEqual(len(compile_reviewed(rows,test)),1)
        with self.assertRaisesRegex(ValueError,"Recouvrement"):
            separate([dict(id="3",family="train",user=" AUTRE MESSAGE ")],test)
