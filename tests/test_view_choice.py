import json
import unittest

from companion.objectives import parse_views
from companion.view_choice import choose


class ViewTests(unittest.TestCase):
    view = [-1, -1, 25, 90, 76, 20]

    def test_current_visibility_and_feasibility_are_mandatory(self):
        self.assertEqual(choose([(-1, 8, 3)], [self.view]), "abstain")
        blocked = self.view[:-1] + [-1]
        self.assertEqual(choose([(2, 7, 1)], [blocked]), "watch 1")
        self.assertEqual(choose([(2, 7, -1)], [blocked]), "abstain")
        self.assertEqual(choose([(2, float("nan"), 1)], [self.view]), "abstain")

    def test_selection_is_equivariant_to_track_order(self):
        scores = [(1, 1, 2), (3, 4, 1)]
        self.assertEqual(choose(scores, [self.view]*2), "inspect 2")
        self.assertEqual(choose(scores[::-1], [self.view]*2), "inspect 1")
        self.assertEqual(choose(scores*2, [self.view]*4), "abstain")
        self.assertEqual(choose([(3, 2, 2)], [self.view]), "abstain")

    def test_bounded_view_rows_must_match_request(self):
        self.assertEqual(parse_views(json.dumps([self.view]), 1), [self.view])
        for payload in [[], [self.view]*2, [[-1, 2, 0, 0, 0, 0]], [[True]*6],
                        [[0, 0, 0, 0, 0, -2]], [[0, 0, 0, 0, 1001, 1]]]:
            with self.assertRaises(ValueError):
                parse_views(json.dumps(payload), 1)
