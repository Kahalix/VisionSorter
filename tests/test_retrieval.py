"""Small checks for review priorities and nearest-neighbor ties."""

import unittest

import numpy as np

from ml.similarity.retrieval import neighbors
from ml.similarity.review_graph import inspect_graph


class RetrievalTest(unittest.TestCase):
    def test_self_excluded_with_equal_neighbors(self):
        matrix = np.ones((13, 13))
        np.fill_diagonal(matrix, -np.inf)
        top, within, gaps = neighbors(matrix, np.array(["Apple"] * 11 + ["Grape"] * 2))
        self.assertEqual(top[12], list(range(10)))
        self.assertEqual(within[12], [11])
        self.assertEqual(gaps[12], 0)
        self.assertNotIn(0, top[0])

    def test_one_link_between_two_triangles(self):
        edges = {(0, 1), (1, 2), (0, 2), (2, 3), (3, 4), (3, 5), (4, 5)}
        groups, bridges, cuts, _ = inspect_graph(range(7), edges, {})
        self.assertEqual(groups, [list(range(6))])
        self.assertEqual(bridges, {(2, 3): [3, 3]})
        self.assertEqual(cuts, [2, 3])
