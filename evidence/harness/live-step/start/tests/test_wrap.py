import unittest

from textkit.wrap import wrap


class Wrap(unittest.TestCase):
    def test_fills_a_line_to_its_width(self):
        self.assertEqual(wrap("aa bb cc", 5), ["aa bb", "cc"])

    def test_no_line_is_longer_than_the_width(self):
        self.assertEqual(wrap("abcdefgh ij", 3), ["abc", "def", "gh", "ij"])

    def test_a_blank_line_stays(self):
        self.assertEqual(wrap("one\n\ntwo", 10), ["one", "", "two"])

    def test_a_width_under_one_is_refused(self):
        with self.assertRaises(ValueError):
            wrap("a", 0)


if __name__ == "__main__":
    unittest.main()
