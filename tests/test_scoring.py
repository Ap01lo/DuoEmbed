import unittest
import numpy as np
from duoembed.scoring import align_to_clean, presence, pair_hits, eer_percent


class Scoring(unittest.TestCase):
    def test_alignment_and_presence(self):
        refs = np.eye(3)
        clean = refs[[[0, 1], [1, 2]]]
        slots = clean[:, ::-1]
        np.testing.assert_array_equal(align_to_clean(slots, clean), clean)
        np.testing.assert_array_equal(presence(slots, refs), [[1, 1, 0], [0, 1, 1]])

    def test_duplicates_miss(self):
        refs = np.eye(3)
        slots = refs[[[1, 0], [2, 2]]]
        hits = pair_hits(slots, np.stack([refs, refs]), [[0, 1], [1, 2]])
        np.testing.assert_array_equal(hits, [True, False])

    def test_eer(self):
        for scores, answer in [([0, 1], 0), ([1, 0], 100), ([0, 0], 50)]:
            self.assertAlmostEqual(eer_percent([0, 1], scores), answer)
        with self.assertRaises(ValueError):
            eer_percent([0], [1])
