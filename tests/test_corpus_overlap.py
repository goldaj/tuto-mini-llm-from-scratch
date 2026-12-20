import unittest
from lecon09 import check_overlap, normalized

class TestOverlap(unittest.TestCase):
    def test_unicode(self):
        self.assertEqual(normalized("Été"), normalized("E\u0301te\u0301"))

    def test_cross_split(self):
        text = "un deux trois quatre cinq six sept huit neuf dix"
        with self.assertRaises(ValueError):
            check_overlap([[{"id":"a","text":text}], [{"id":"b","text":text+" onze"}]])

    def test_unrelated(self):
        check_overlap([[{"id":"a","text":"un deux trois quatre cinq"}],
                       [{"id":"b","text":"six sept huit neuf dix"}]])
