import unittest
from pretrained_llm.catalog import estimates

class CatalogTests(unittest.TestCase):
    def test_sizes_and_licenses(self):
        low, high = estimates(4), estimates(16)
        self.assertEqual(len(low), 3)
        self.assertAlmostEqual(low[0]["raw_weights_gb"], .85)
        self.assertAlmostEqual(high[0]["raw_weights_gb"], 3.4)
        self.assertTrue(all(x["license"] == "Apache-2.0" for x in low))
    def test_invalid_precision(self):
        with self.assertRaises(ValueError):
            estimates(3)
