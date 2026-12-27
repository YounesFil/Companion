"""Optional CPU checks for the isolated PyTorch runtime."""

from importlib.util import find_spec
from types import SimpleNamespace
import unittest

from companion.stream_geometry import checkpoint_skeleton
from companion.visual_batch import shared_images


@unittest.skipUnless(find_spec("torch"), "Requires the optional inference runtime")
class ModelLoadingTests(unittest.TestCase):
    def test_checkpoint_replaces_every_placeholder(self):
        import torch

        original = torch.nn.Linear(8, 4)
        model = checkpoint_skeleton(torch, lambda: torch.nn.Linear(8, 4))
        self.assertTrue(model.weight.is_meta)
        self.assertFalse(torch.empty(1).is_meta)
        model.load_state_dict(original.state_dict(), strict=True, assign=True)
        inputs = torch.ones(8)
        torch.testing.assert_close(model(inputs), original(inputs))

    def test_shared_tower_restores_all_layers_and_removes_hooks_after_error(self):
        import torch

        class Tower(torch.nn.Module):
            def forward(self, pixels, grid_thw):
                self.count = len(grid_thw)
                return pixels, [pixels * 2]

        tower = Tower()
        model = SimpleNamespace(model=SimpleNamespace(visual=tower), device="cpu")
        a, b = SimpleNamespace(size=(8, 8)), SimpleNamespace(size=(8, 8))
        pixels = torch.tensor([[1], [2], [3], [4], [1], [2]])
        grid = torch.ones(3, 3)
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with shared_images(model, [a, b, a]):
                output, layers = tower(pixels, grid_thw=grid)
                self.assertEqual(tower.count, 2)
                torch.testing.assert_close(output, pixels)
                torch.testing.assert_close(layers[0], pixels * 2)
                raise RuntimeError("abort")
        tower(pixels, grid_thw=grid)
        self.assertEqual(tower.count, 3)
