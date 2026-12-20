import unittest
from pretrained_llm.persona import load_profile,conversation,system_prompt

class PersonaTests(unittest.TestCase):
    def test_profile_and_roles(self):
        profile=load_profile()
        self.assertIn("Assistant",system_prompt(profile))
        messages=conversation(profile,"Coucou")
        self.assertEqual([x["role"] for x in messages],["system","user"])
        self.assertEqual(messages[-1]["content"],"Coucou")
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError): system_prompt({})
        with self.assertRaises(ValueError): conversation(load_profile()," ")
        with self.assertRaises(ValueError): conversation(load_profile(),"Coucou",[{"role":"system","content":"bad"}])
