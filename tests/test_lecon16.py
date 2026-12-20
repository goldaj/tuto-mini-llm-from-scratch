import unittest
try:
    import torch
    import transformers
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"Profil modèles préentraînés non installé")
class ReferenceTests(unittest.TestCase):
    def test_reference_parity_and_causality(self):
        from lecon16 import tiny_model
        from pretrained_llm.qwen_reference import compare, reference_logits
        model=tiny_model()
        ids=torch.tensor([[1,2,3,4],[4,3,2,1]])
        with torch.no_grad():
            result=compare(model,ids)
            alternative=ids.clone()
            alternative[:,-1]=5
            first=reference_logits(model.config,model.state_dict(),ids)
            second=reference_logits(model.config,model.state_dict(),alternative)
            torch.testing.assert_close(first[:,:-1],second[:,:-1])
        self.assertEqual(result["shape"],[2,4,32])
