"""Unit tests for the Pixel-AUPRO implementation in ``utils/metrics.py``.

Run with::

    python -m unittest discover -s tests -v
"""
import unittest

import numpy as np

from utils.metrics import (
    DEFAULT_PRO_FPR,
    _trapezoid,
    cal_pro_score,
    cal_pro_score_legacy,
    compute_pro_curve,
)


def _naive_aupro_curve(masks, amaps):
    """Reference PRO curve computed straight from the definition.

    For every unique score ``t`` the positive set is ``{score >= t}``; the point
    is ``(fraction of normal pixels above t, mean over GT components of the
    fraction of their pixels above t)``.  Only intended for tiny inputs.
    """
    masks = np.asarray(masks) > 0
    amaps = np.asarray(amaps)
    n_images = masks.shape[0]

    regions = []
    for i in range(n_images):
        from scipy.ndimage import label

        labeled, n_comp = label(masks[i], np.ones((3, 3), dtype=int))
        for k in range(1, n_comp + 1):
            regions.append((i, labeled == k))

    num_ok = int((~masks).sum())
    fprs, pros = [0.0], [0.0]
    for t in np.unique(amaps)[::-1]:
        above = amaps >= t
        fprs.append(float((above & ~masks).sum()) / num_ok)
        pros.append(
            float(np.mean([above[i][reg].sum() / reg.sum() for i, reg in regions]))
        )
    fprs.append(1.0)
    pros.append(1.0)
    return np.asarray(fprs), np.asarray(pros)


class TestComputeProCurve(unittest.TestCase):
    def test_matches_definition_on_random_inputs(self):
        rng = np.random.default_rng(0)
        for seed in range(5):
            n, h, w = 4, 12, 12
            masks = np.zeros((n, h, w), dtype=np.float32)
            for i in range(n):
                cy, cx = rng.integers(1, h - 3, size=2)
                masks[i, cy:cy + 2, cx:cx + 3] = 1
            amaps = rng.normal(0, 1, size=(n, h, w)).astype(np.float32)
            amaps[masks > 0] += 1.5

            fprs, pros = compute_pro_curve(masks, amaps)
            ref_fprs, ref_pros = _naive_aupro_curve(masks, amaps)
            np.testing.assert_allclose(fprs, ref_fprs, atol=1e-12)
            np.testing.assert_allclose(pros, ref_pros, atol=1e-12)

    def test_perfect_separation_gives_aupro_one(self):
        masks = np.zeros((1, 8, 8), dtype=np.float32)
        masks[0, 2:5, 2:5] = 1
        amaps = masks.copy()
        self.assertAlmostEqual(cal_pro_score(masks, amaps), 1.0, places=12)

    def test_curve_endpoints(self):
        rng = np.random.default_rng(1)
        masks = np.zeros((2, 8, 8), dtype=np.float32)
        masks[0, 3:5, 3:5] = 1
        amaps = rng.normal(size=(2, 8, 8)).astype(np.float32)
        fprs, pros = compute_pro_curve(masks, amaps)
        self.assertEqual((fprs[0], pros[0]), (0.0, 0.0))
        self.assertEqual((fprs[-1], pros[-1]), (1.0, 1.0))
        self.assertTrue(np.all(np.diff(fprs) >= 0))
        self.assertTrue(np.all(np.diff(pros) >= -1e-12))

    def test_degenerate_cases_return_zero_without_nan(self):
        # no anomalous pixel at all
        masks = np.zeros((2, 8, 8), dtype=np.float32)
        amaps = np.random.default_rng(2).normal(size=(2, 8, 8)).astype(np.float32)
        self.assertEqual(cal_pro_score(masks, amaps), 0.0)

        # constant anomaly maps
        masks = np.ones((1, 4, 4), dtype=np.float32)
        amaps = np.full((1, 4, 4), 3.0, dtype=np.float32)
        self.assertFalse(np.isnan(cal_pro_score(masks, amaps)))
        self.assertEqual(cal_pro_score(masks, amaps), 0.0)

        # single anomalous pixel (the old implementation returned NaN here)
        masks = np.zeros((1, 8, 8), dtype=np.float32)
        masks[0, 4, 4] = 1
        amaps = np.zeros((1, 8, 8), dtype=np.float32)
        amaps[0, 4, 4] = 1.0
        score = cal_pro_score(masks, amaps)
        self.assertFalse(np.isnan(score))
        self.assertAlmostEqual(score, 1.0, places=12)

    def test_invalid_expect_fpr(self):
        masks = np.zeros((1, 4, 4), dtype=np.float32)
        masks[0, 1, 1] = 1
        amaps = np.zeros((1, 4, 4), dtype=np.float32)
        amaps[0, 1, 1] = 1
        with self.assertRaises(ValueError):
            cal_pro_score(masks, amaps, expect_fpr=0.0)


class TestTrapezoid(unittest.TestCase):
    def test_constant_one(self):
        x = np.linspace(0, 0.3, 50)
        self.assertAlmostEqual(_trapezoid(x, np.ones_like(x), x_max=0.3), 0.3, places=10)

    def test_interpolation_at_x_max(self):
        x = np.array([0.0, 0.5])          # curve is PRO = fpr
        y = np.array([0.0, 0.5])
        # integral up to 0.3 of the line y = x -> 0.045
        self.assertAlmostEqual(_trapezoid(x, y, x_max=0.3), 0.045, places=12)


class TestLegacyKept(unittest.TestCase):
    def test_legacy_still_runs(self):
        masks = np.zeros((2, 16, 16), dtype=np.float32)
        masks[0, 4:8, 4:8] = 1
        amaps = np.random.default_rng(3).normal(size=(2, 16, 16)).astype(np.float32)
        amaps[masks > 0] += 1.0
        legacy = cal_pro_score_legacy(masks, amaps, max_step=50)
        self.assertTrue(np.isfinite(legacy))
        self.assertTrue(0.0 <= legacy <= 1.0)


if __name__ == "__main__":
    unittest.main()
