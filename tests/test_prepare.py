import threading
import unittest
from unittest.mock import Mock, patch

from diagnostics.workbench import Workbench


class PrepareTests(unittest.TestCase):
    def test_baseline_does_not_open_camera_or_load_models(self):
        with Workbench(0, camera=Mock()) as host:
            self.assertEqual(host.prepare(), {})
            self.assertEqual(host.inference, {})
            self.assertEqual(host.camera.mock_calls, [])

    @patch("diagnostics.workbench.installed", return_value=True)
    def test_reuses_instances_and_does_not_create_a_view(self, installed):
        with Workbench(0, camera=Mock()) as host:
            routes = ("/temporal", "/review", "/objects", "/articulation")
            host.models = {route: Mock() for route in routes}
            host.slots = {route: threading.Lock() for route in routes}
            for _ in range(2):
                self.assertEqual(host.prepare(), dict.fromkeys(routes, True))
            for model in host.models.values():
                model.assert_called_once_with()
            host.inference["/temporal"].surfaces.assert_not_called()
            self.assertIsNotNone(host.last_temporal)
            self.assertEqual(host.camera.mock_calls, [])

    @patch("diagnostics.workbench.installed", return_value=False)
    def test_optional_model_failure_releases_slot_and_can_retry(self, installed):
        with Workbench(0, camera=Mock()) as host:
            host.models = {"/temporal": Mock(side_effect=[RuntimeError("local path"), Mock()])}
            host.slots["/temporal"] = threading.Lock()
            self.assertEqual(host.prepare(), {"/temporal": False})
            self.assertFalse(host.slots["/temporal"].locked())
            self.assertEqual(host.prepare(), {"/temporal": True})

    @patch("companion.visual.multiprocessing.get_context")
    def test_idle_reviewer_may_exit_before_first_reply_is_read(self, context):
        from companion.visual import VisualReviewer

        model = VisualReviewer()
        model.pipe = Mock()
        model.process = Mock(exitcode=0)
        model.process.is_alive.return_value = False
        parent, child = Mock(), Mock()
        parent.poll.return_value = False
        context.return_value.Pipe.return_value = (parent, child)
        self.assertFalse(model.ready())
        context.return_value.Process.return_value.start.assert_called_once()
        child.close.assert_called_once()
        parent.poll.return_value = True
        parent.recv_bytes.return_value = b"ready"
        self.assertTrue(model.ready())
        model.close()
