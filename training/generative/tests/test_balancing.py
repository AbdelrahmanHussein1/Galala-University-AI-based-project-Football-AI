import unittest
import numpy as np
from training.generative.balancing import clip_weights, weighted_stats


class BalancingTests(unittest.TestCase):
    def test_each_clip_gets_equal_total_probability(self):
        weights = clip_weights([78, 7, 12])
        self.assertAlmostEqual(float(weights[:78].sum()), 1/3)
        self.assertAlmostEqual(float(weights[78:85].sum()), 1/3)
        self.assertAlmostEqual(float(weights[85:].sum()), 1/3)
        self.assertAlmostEqual(float(weights.sum()), 1)

    def test_normalization_is_clip_balanced(self):
        data = np.array([[0], [0], [0], [10]], dtype=np.float32)
        mean, std = weighted_stats(data, clip_weights([3, 1]), 0.05)
        self.assertAlmostEqual(float(mean[0,0]), 5)
        self.assertAlmostEqual(float(std[0,0]), 5)

    def test_invalid_counts_are_rejected(self):
        with self.assertRaises(ValueError): clip_weights([3, 0])

if __name__ == '__main__': unittest.main()
