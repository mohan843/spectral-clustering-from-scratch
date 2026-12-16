import unittest

from spectral import affinity_matrix, load_csv, spectral_cluster, spectral_embedding, squared_distance


class SpectralTests(unittest.TestCase):
    def setUp(self): self.points = [[0, 0], [0.2, 0], [5, 5], [5.2, 5], [10, 0], [10.2, 0]]

    def test_affinity_properties(self):
        matrix = affinity_matrix(self.points, gamma=0.1)
        self.assertEqual(matrix[0][0], 0.0)
        self.assertEqual(matrix[0][1], matrix[1][0])
        self.assertGreater(matrix[0][1], matrix[0][2])
        self.assertEqual(squared_distance([0, 0], [3, 4]), 25)

    def test_embedding_shape_and_determinism(self):
        first = spectral_embedding(self.points, dimensions=2, iterations=30, seed=3)
        second = spectral_embedding(self.points, dimensions=2, iterations=30, seed=3)
        self.assertEqual(first, second)
        self.assertEqual((len(first), len(first[0])), (6, 2))

    def test_cluster_groups(self):
        labels = spectral_cluster(self.points, clusters=3, gamma=0.1, seed=3)
        self.assertEqual(len(set(labels)), 3)
        self.assertEqual(labels, spectral_cluster(self.points, clusters=3, gamma=0.1, seed=3))

    def test_loader_and_validation(self):
        identifiers, points = load_csv("data/points.csv")
        self.assertEqual(len(identifiers), 9); self.assertEqual(len(points[0]), 2)
        with self.assertRaises(ValueError): affinity_matrix([], 1)
        with self.assertRaises(ValueError): spectral_cluster([[0, 0]], 2)


if __name__ == "__main__": unittest.main()
