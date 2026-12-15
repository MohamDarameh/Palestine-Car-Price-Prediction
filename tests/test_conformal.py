import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import conformal as cp


class ConformalTests(unittest.TestCase):
    def test_group_rank(self):
        # 19 groups, rank 18. Duplicate group zero has maximum 100.
        self.assertEqual(cp.quantile(list(range(19))+[100], list(range(19))+[0]), 18)
        with self.assertRaises(ValueError):
            cp.quantile([1]*8, range(8))

    def test_split(self):
        frame = pd.DataFrame({cp.GROUP: np.repeat(range(100), 3)})
        a, b = cp.partition(frame)
        self.assertFalse(set(a[cp.GROUP]) & set(b[cp.GROUP]))
        self.assertEqual(len(a)+len(b), len(frame))

    def test_bounds(self):
        lo, hi = cp.bounds(np.array([100, 100000]), .3)
        np.testing.assert_allclose(lo, [0, 70000])
        np.testing.assert_allclose(hi, [15100, 130000])

    def test_fail_closed(self):
        with patch.object(cp, "META") as meta, patch.object(cp.joblib, "load") as load:
            meta.read_bytes.return_value = b"modified"
            with self.assertRaises(ValueError):
                cp.verified()
            load.assert_not_called()
