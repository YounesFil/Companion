import unittest
from unittest.mock import patch

from companion.reviewer import Reviewer, validate


class ReviewTests(unittest.TestCase):
    def test_closed_vocabulary(self):
        valid = dict(scene="bedroom", focus="book", action="rest", fault="none")
        self.assertEqual(validate(valid), valid)
        for bad in (None, {}, valid | {"extra": "data"}, valid | {"action": "execute"}):
            with self.assertRaises(ValueError):
                validate(bad)

    def test_detail_fields_require_a_complete_bounded_observation(self):
        scene = dict(scene="workspace", focus="person", action="observe", fault="none",
                     activity="reading", people="one", item="book", cell="middle-left",
                     relation="in hand")
        self.assertEqual(validate(scene), scene)
        for motion in ("left", "right", "up", "down", "still", "uncertain"):
            self.assertEqual(validate(scene | {"motion": motion})["motion"], motion)
        with self.assertRaises(ValueError):
            validate(scene | {"motion": "execute"})
        for bad in (scene | {"cell": "x"}, scene | {"item": "arbitrary text"},
                    {k: v for k, v in scene.items() if k != "people"}):
            with self.assertRaises(ValueError):
                validate(bad)

    def test_unprotected_process_never_receives_an_image(self):
        model = Reviewer()
        model.process = type("Running", (), {"poll": lambda self: None})()
        with patch.object(model, "_request", return_value=(200, b"")) as send:
            try:
                with self.assertRaises(RuntimeError):
                    model.review(None, "flying")
                self.assertEqual(send.call_count, 2)
                self.assertEqual(send.call_args.args[1], b"{}")
            finally:
                model.timer.cancel()
