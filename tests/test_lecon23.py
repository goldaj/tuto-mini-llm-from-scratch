import tempfile
import unittest
from pathlib import Path
from pretrained_llm.memory import Memory,add_context
from pretrained_llm.persona import conversation,load_profile

class MemoryTests(unittest.TestCase):
    def test_explicit_memory_retrieval_and_delete(self):
        with tempfile.TemporaryDirectory() as d:
            location=Path(d)/"memory.sqlite"
            memory=Memory(location)
            memory.add("a","Le jardin a des roses","univers fictif")
            memory.add("b","La cuisine a une table","univers fictif")
            self.assertEqual(Memory(location).search("roses")[0]["id"],"a")
            self.assertEqual(memory.search("inconnu"),[])
            messages=conversation(load_profile(),"Des roses ?")
            enriched=add_context(messages,memory.search("roses"),{"room":"jardin"})
            self.assertIn("jardin",enriched[0]["content"])
            self.assertNotIn("roses",messages[0]["content"])
            self.assertTrue(memory.remove("a"))
            self.assertEqual(memory.search("roses"),[])
