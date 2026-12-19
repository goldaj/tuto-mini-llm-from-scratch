import unittest
from mini_llm.tokenizer import BPE
from mini_llm.conversation import Conversation, supervised_tokens

class ConversationTests(unittest.TestCase):
    def test_mask_multiturn(self):
        tok=BPE()
        row={"messages":[{"role":"user","content":"A"},{"role":"assistant","content":"B"},
                         {"role":"user","content":"C"},{"role":"assistant","content":"D"}]}
        x,y=supervised_tokens(tok,row,32)
        self.assertEqual(len(x),len(y))
        self.assertEqual([i for i in y if i!=-100],[66,tok.end_token,68,tok.end_token])
    def test_bounded_history_and_reset(self):
        tok=BPE()
        session=Conversation(tok,12)
        session.remember("A",[66])
        self.assertIn(66,session.prompt("C"))
        session.remember("C",[68])
        session.remember("E",[70])
        result=session.prompt("F")
        self.assertLessEqual(len(result),12)
        self.assertNotIn(66,result)
        session.reset()
        self.assertEqual(session.prompt("F"),tok.prompt("F"))
    def test_invalid_or_overlong(self):
        tok=BPE()
        with self.assertRaises(ValueError):
            supervised_tokens(tok,{"user":"a","assistant":""},8)
        with self.assertRaises(ValueError):
            Conversation(tok,8).prompt("long long long")
