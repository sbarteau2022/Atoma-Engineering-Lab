import unittest

from textkit.table import table


class Table(unittest.TestCase):
    def test_columns_stand_two_spaces_apart(self):
        self.assertEqual(table([["a", "bb"], ["ccc", "d"]]), ["a    bb", "ccc  d"])

    def test_a_short_row_has_empty_cells(self):
        self.assertEqual(table([["a"], ["b", "cc"]]), ["a", "b  cc"])

    def test_a_right_column(self):
        self.assertEqual(table([["x", 1], ["y", 100]], right=(1,)), ["x    1", "y  100"])

    def test_no_rows(self):
        self.assertEqual(table([]), [])


if __name__ == "__main__":
    unittest.main()
