import unittest

import numpy as np

from companion.visual import VisualReviewer, decide


class VisualDecisionTests(unittest.TestCase):
    rows = [["bicycle", 30, 50, 10, 0, "new"], ["company", 70, 30, 20, 40, "observed"]]

    def test_filtered_target_maps_back_to_original_track(self):
        def ask(prompts, limit):
            if limit == 2:
                self.assertIn("bicycle", prompts[0])
                self.assertIn("human face", prompts[1])
                return ["no", "yes"]
            self.assertNotIn("bicycle", prompts[0])
            return ["inspect 1"]

        self.assertEqual(decide(ask, "flying", (), self.rows, (50, 80, 40)), {"objective": "inspect 2"})

    def test_unverified_subject_and_unlisted_action_are_rejected(self):
        for answer in ("yes or no", "unsure", "yes"):
            def ask(prompts, limit):
                return [answer]*len(prompts) if limit == 2 else ["inspect 3"]
            self.assertEqual(decide(ask, "flying", (), self.rows, ()), {"objective": "abstain"})

    def test_two_faces_share_a_check_but_keep_distinct_indices(self):
        def ask(prompts, limit):
            self.assertEqual(len(prompts), 1)
            return ["yes" if limit == 2 else "watch 2"]
        options = [self.rows[1], ["company", 10, 20, 20, 10, "new"]]
        self.assertEqual(decide(ask, "surface", (), options, ()), {"objective": "watch 2"})

    def test_unsupported_scene_answers_do_not_become_commands(self):
        result = decide(lambda prompts, _: ["take off"]*len(prompts), "palm", (), [], ())
        self.assertEqual(result["action"], "observe")
        self.assertEqual(result["motion"], "uncertain")
        self.assertEqual(result["fault"], "unclear")

    def test_no_startup_for_invalid_request(self):
        model = VisualReviewer()
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            model.review(image, "flying", options=self.rows)
        with self.assertRaises(ValueError):
            model.review(image, "invalid")
        self.assertIsNone(model.process)
