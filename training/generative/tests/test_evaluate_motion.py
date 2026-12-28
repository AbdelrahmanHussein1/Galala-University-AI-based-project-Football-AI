import unittest
import numpy as np
from training.generative.evaluate_motion import compare


class MotionEvaluationTests(unittest.TestCase):
    def test_identical_reference_has_zero_nearest_error_and_bone_deviation(self):
        rng = np.random.default_rng(4)
        real = rng.normal(size=(4, 8, 14, 7)).astype('float32')
        result = compare(real.copy(), real)
        self.assertAlmostEqual(result['nearest_train_rms_mean'], 0, places=6)
        self.assertTrue(np.isfinite(result['bone_length_deviation_m']))
        self.assertGreater(result['num_samples'], 0)

    def test_shape_and_nonfinite_values_rejected(self):
        real = np.zeros((4, 8, 14, 7), dtype='float32')
        with self.assertRaises(ValueError): compare(np.zeros((2, 7)), real)
        bad = real.copy(); bad[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError): compare(bad, real)

if __name__ == '__main__': unittest.main()
