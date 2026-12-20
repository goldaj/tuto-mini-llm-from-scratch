import unittest
from pretrained_llm.chat import ChatEngine
from pretrained_llm.persona import load_profile

class Fake:
    def reply(self,messages,max_tokens):
        self.messages=messages
        return "Salut !"

class EngineTests(unittest.TestCase):
    def test_contract_history_and_reset(self):
        fake=Fake()
        engine=ChatEngine(fake,load_profile(),max_turns=1)
        self.assertEqual(engine.request({"message":"Un","state":{"room":"jardin"}}),{"ok":True,"answer":"Salut !"})
        self.assertIn("jardin",fake.messages[0]["content"])
        engine.reply("Deux")
        self.assertEqual(len(engine.history),2)
        self.assertEqual(engine.history[0]["content"],"Deux")
        self.assertTrue(engine.request({"action":"reset"})["ok"])
        self.assertEqual(engine.history,[])
        with self.assertRaises(ValueError): engine.request({"action":"unknown"})
