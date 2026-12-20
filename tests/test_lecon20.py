import unittest
try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"PyTorch non installé")
class LoRATests(unittest.TestCase):
    def test_initial_and_merged_parity(self):
        from pretrained_llm.lora_manual import LoRALinear,experiment
        base=torch.nn.Linear(8,6)
        model=LoRALinear(base)
        x=torch.randn(3,8)
        torch.testing.assert_close(base(x),model(x))
        self.assertFalse(base.weight.requires_grad)
        report=experiment()
        self.assertLess(report["final_loss"],report["initial_loss"]/10)
        self.assertEqual(report["trainable"],28)
