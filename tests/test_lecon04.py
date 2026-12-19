import unittest
from lecon04 import attention, softmax


class TestAttention(unittest.TestCase):
    def test_mask_and_normalization(self):
        x = [[1., 0.], [0., 1.], [1., 1.]]
        _, weights = attention(x, x, x)
        for i, row in enumerate(weights):
            self.assertAlmostEqual(sum(row), 1.)
            self.assertEqual(row[i+1:], [0.] * (len(x)-i-1))

    def test_future_cannot_change_past(self):
        x = [[1., 0.], [0., 1.], [1., 1.]]
        y = x[:2] + [[100., -100.]]
        self.assertEqual(attention(x, x, x)[0][:2],
                         attention(y, y, y)[0][:2])

    def test_uniform_average(self):
        out, _ = attention([[0.], [0.]], [[1.], [2.]], [[2.], [4.]])
        self.assertEqual(out, [[2.], [3.]])

    def test_stable_softmax(self):
        self.assertAlmostEqual(sum(softmax([1000., 1001.])), 1.)

    def test_invalid_shapes(self):
        with self.assertRaises(ValueError):
            attention([[1.]], [[1., 2.]], [[1.]])
