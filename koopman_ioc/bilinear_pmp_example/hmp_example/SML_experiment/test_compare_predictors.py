"""Run with Python from VS Code or unittest discovery in this directory."""

import unittest

import numpy as np

import compare_predictors as cp


class PredictionTests(unittest.TestCase):
    def test_wrapped_heading_and_position_units(self):
        actual = np.array([[0, 0, np.deg2rad(179)]])
        predicted = np.array([[0.03, -0.04, np.deg2rad(-179)]])
        np.testing.assert_allclose(cp.errors(predicted, actual), [[5, 2]])

    def test_reference_recordings(self):
        trials = cp.load_trials()
        weights = cp.fit(trials)
        paths, counts, rmse, check = cp.evaluate(trials, weights)
        h = 2 * cp.HZ
        np.testing.assert_array_equal(counts[h], [399, 400, 315, 400, 1514])
        np.testing.assert_allclose(rmse[h, -1], [[1.711, 12.941], [5.770, 19.563],
                                                 [4.392, 5.739]], atol=0.0005)
        np.testing.assert_allclose(np.sqrt(np.mean(check[:, :, 0]**2, axis=1)),
                                   [1.80, 5.46, 4.37], atol=0.005)

        # Independently advance one start with scalar controls, without re-lifting.
        for i in cp.TEST:
            d = trials[i]
            z = linear = cp.lift(d[:1])[0]
            x, y, theta = d[0, :3]
            for v, w in d[:cp.STEPS, 3:]:
                z = np.r_[z, v*z, w*z] @ weights[0]
                linear = np.r_[linear, v, w] @ weights[1]
                x += v * np.cos(theta) / cp.HZ
                y += v * np.sin(theta) / cp.HZ
                theta += w / cp.HZ
            np.testing.assert_allclose(paths[i][:, -1],
                                       [z[1:4], linear[1:4], [x, y, theta]], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
