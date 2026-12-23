import unittest

import numpy as np

from companion.temporal import fuse, parse_prompt


class TemporalTests(unittest.TestCase):
    def test_clamps_fusion_to_supported_region(self):
        depth = np.full((20, 20), 90, dtype=np.uint8)
        mask = np.zeros_like(depth, dtype=bool)
        mask[5:15, 5:15] = True
        depth[6:14, 6:14] = 200
        result = fuse(depth, mask)
        self.assertTrue((result[mask] == 200).all())
        self.assertTrue((result[~mask] == 90).all())
        self.assertEqual(depth[5, 5], 90)

    def test_far_or_oversized_targets_do_not_gain_depth(self):
        depth = np.full((20, 20), 90, dtype=np.uint8)
        mask = np.zeros_like(depth, dtype=bool)
        mask[:5] = True
        self.assertIs(fuse(depth, mask), depth)
        depth[:] = 220
        self.assertIs(fuse(depth, ~mask), depth)

    def test_prompts_require_bounded_nonempty_regions(self):
        self.assertEqual(parse_prompt(""), ("", None))
        self.assertEqual(parse_prompt("head,0,0,1,1"), ("head", (0, 0, 1, 1)))
        for raw in ("arm,0,0,1,1", "head,0,nan,1,1", "hand,1,0,0,1", "hand,0,0,1,1.2"):
            with self.assertRaises(ValueError):
                parse_prompt(raw)
