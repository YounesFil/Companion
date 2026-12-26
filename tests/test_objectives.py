import json
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from companion.reviewer import Reviewer
from companion.objectives import objective_prompt, parse_drives, parse_options
from diagnostics.workbench import Workbench


class ObjectiveTests(unittest.TestCase):
    def test_request_local_choices(self):
        row = ["cup", 32, 65, 12, 0, "lost"]
        options = parse_options(json.dumps([row]))
        prompt, choices = objective_prompt(options, parse_drives("[50,20,90]"))
        self.assertEqual(choices, ["abstain", "watch 1", "inspect 1"])
        self.assertIn("lost", prompt)
        self.assertIn("(50, 20, 90)", prompt)

    def test_reject_free_text_invalid_counts_and_out_of_range_observations(self):
        row = ["company", 50, 50, 10, 40, "new"]
        for value in [{}, [row]*7, [["follow me", *row[1:]]], [[*row[:-1], "run"]],
                      [["cup", True, *row[2:]]], [["cup", 101, *row[2:]]]]:
            with self.assertRaises(ValueError):
                parse_options(json.dumps(value))
        for raw in ["{}", "[1,true,2]", "[1,2,101]", "[1,2]"]:
            with self.assertRaises(ValueError):
                parse_drives(raw)

    def test_idle_collection_respects_active_inference(self):
        host = Workbench.__new__(Workbench)
        stream = Mock()
        slot = threading.Lock()
        host.inference = {"/temporal": stream}
        host.slots = {"/temporal": slot}
        host.last_temporal = 1
        with patch("diagnostics.workbench.monotonic", return_value=40):
            with slot:
                host.service_actions()
                stream.close.assert_not_called()
            host.service_actions()
            host.service_actions()
        stream.close.assert_called_once()
        stream.model.torch.cuda.empty_cache.assert_called_once()
        self.assertEqual(host.inference, {})
        self.assertIsNone(host.last_temporal)

    def test_review_rejects_unoffered_track_and_unexpected_fields(self):
        image = np.zeros((24, 32, 3), np.uint8)
        options = [["cup", 32, 65, 12, 0, "new"]]
        reviewer = Reviewer()

        def run(result):
            raw = json.dumps({"choices": [{"message": {"content": json.dumps(result)}}]})
            with patch.object(reviewer, "ready", return_value=True), \
                    patch.object(reviewer, "_request", return_value=(200, raw)):
                return reviewer.review(image, "flying", (image, image), options=options)

        self.assertEqual(run({"objective": "inspect 1"}), {"objective": "inspect 1"})
        for invalid in [{"objective": "inspect 2"}, {"objective": "abstain", "x": 0}]:
            with self.assertRaises(ValueError):
                run(invalid)
