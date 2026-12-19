"""Régressions ciblées par l'audit des 13 leçons."""
import math
import unittest
from lecon02 import cross_entropy, negative_log_likelihood, train
from lecon03 import CharMLP, BOS, EOS
from lecon04 import softmax
from mini_llm.tokenizer import BPE

class AuditRegressions(unittest.TestCase):
    def test_nll_not_clipped(self):
        self.assertEqual(cross_entropy([[0., -1000.]], [(0,1)]), 1000.)
        self.assertAlmostEqual(negative_log_likelihood([1000., 1000.], 0), math.log(2))
        model = CharMLP.new([BOS, EOS, "a", "b"],1,1,1,7)
        model.w2 = [[0.]*4]
        model.b2 = [0., -1200., 0., 0.]
        self.assertAlmostEqual(model.loss((0,),1),1200.+math.log(3))
    def test_invalid_indices_and_scores(self):
        with self.assertRaises(ValueError): train([(-1,0)],2)
        with self.assertRaises(ValueError): softmax([float("inf")])
    def test_bpe_iterables_and_invalid_merges(self):
        tok=BPE().fit(["été été"])
        self.assertEqual(tok.decode(iter(tok.encode("été"))),"été")
        with self.assertRaises(ValueError): tok.decode([True])
        with self.assertRaises(ValueError): BPE([(1,2),(1,2)])
