import unittest

from tests.visit_score import assess, evidence_ms


class VisitScoreTest(unittest.TestCase):
    def test_signal_time_skips_repeat_draws_and_gaps(self):
        rows = [[t, media, *([0] * 8), bits] for t, media, bits in
                [(0, 0, 1), (10, 0, 3), (90, 80, 1), (300, 160, 0)]]
        times = evidence_ms(rows)
        self.assertEqual(times["pose"], 80)
        self.assertEqual(times["pose_wrist"], 80)
        self.assertEqual(times["wrist_alert"], 0)
        self.assertIsNone(evidence_ms([row[:10] for row in rows]))

    def setUp(self):
        self.rows = [[t, t, 1, 5000, 2000, 0, 1, 1] for t in range(0, 601, 100)]
        self.box = (8, .4, .1, .2, .4)
        self.labels = {frame: [self.box] for frame in range(1, 8)}

    def test_hold_requires_same_owner(self):
        self.assertEqual(assess(self.rows, self.labels, 10)["holds"], 1)
        for keys, reason in [([None], "excluded"), ([9], "changed"),
                             ([8, 9], "ambiguous"), ([], "outside")]:
            self.labels[4] = [(key, *self.box[1:]) for key in keys]
            result = assess(self.rows, self.labels, 10)
            self.assertEqual(result["unverified"], 1)
            self.assertEqual(result["draws"][reason], 1)

    def test_no_interpolation_across_lost_evidence(self):
        for index, value in [(0, 800), (1, 800), (3, None), (5, 200), (6, 0)]:
            rows = [row.copy() for row in self.rows]
            rows[3][index] = value
            self.assertEqual(assess(rows, self.labels, 10)["holds"], 0)

    def test_cannot_borrow_identity_after_launch(self):
        self.labels[1] = []
        result = assess(self.rows, self.labels, 10)
        self.assertEqual(result["holds"], 0)
        self.assertEqual(result["draws"]["unknown_start"], 6)
