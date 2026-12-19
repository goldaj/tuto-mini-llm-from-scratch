import unittest
from lecon07 import BPE
from lecon09 import split

class TestData(unittest.TestCase):
    def test_roundtrip(self):
        text = "Été, fleurs et 日本語"
        t = BPE().fit([text]*3)
        self.assertEqual(t.decode(t.encode(text)),text)
    def test_split(self):
        parts=split([{"family":str(i//2)} for i in range(20)])
        sets=[{d["family"] for d in p} for p in parts]
        self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])

try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,"PyTorch non installé")
class TestModel(unittest.TestCase):
    def test_causal(self):
        from lecon06 import Model
        m=Model(256,context=8).eval()
        a=m(torch.tensor([[1,2,3]]))
        b=m(torch.tensor([[1,2,4]]))
        torch.testing.assert_close(a[:,:2],b[:,:2])
    def test_labels(self):
        from lecon11 import example
        x,y=example(BPE(),"A","B",128)
        self.assertEqual(x.shape,y.shape)
        self.assertEqual(y[0,-2:].tolist(),[66,BPE().end_token])
        self.assertTrue((y[0,:-2]==-100).all())
