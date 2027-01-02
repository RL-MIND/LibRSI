import unittest

from librsi.operator_v1.retention import retention_history


def scores(flags):
    return [{"task_id": str(i), "resolved": flag} for i, flag in enumerate(flags)]


class RetentionHistoryTests(unittest.TestCase):
    def test_equal_net_improvements_have_different_costs(self):
        parent = scores([True] * 10 + [False] * 11)
        stable = scores([True] * 11 + [False] * 10)
        churn = scores([False] * 10 + [True] * 11)
        a, = retention_history(parent, [parent, stable])
        b, = retention_history(parent, [parent, list(reversed(churn))])
        self.assertEqual((a["net_gain"], b["net_gain"]), (1, 1))
        self.assertEqual((len(a["gained"]), len(b["gained"])), (1, 11))
        self.assertEqual(a["lost"], [])
        self.assertEqual(b["lost"], list(map(str, range(10))))

    def test_recovery_then_relapse_is_not_continuous_loss(self):
        start = scores([True, True, True, False])
        drop = scores([False, False, True, True])
        later = scores([False, True, False, True])
        _, second, third = retention_history(start, [start, drop, later, drop])
        self.assertEqual(second["persistent_loss"], ["0"])
        self.assertEqual(second["recovered"], ["1"])
        self.assertEqual(third["persistent_loss"], ["0"])
        self.assertEqual(third["lost"], ["0", "1"])
        self.assertEqual(third["recovered"], ["2"])

    def test_incomplete_duplicate_and_unscored_panels_are_rejected(self):
        start = scores([True, False])
        for bad in (start[:1], start[:1] * 2, scores([True, None]),
                    [start[0], dict(start[1], error="timeout")]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                retention_history(start, [start, bad])

    def test_baseline_only_and_empty_inputs(self):
        start = scores([False])
        self.assertEqual(retention_history(start, [start]), [])
        self.assertEqual(retention_history(start, [start, start])[0]["persistent_loss"], [])
        for rows, checkpoints in (([], [[]]), (start, []), (start, [[]])):
            with self.assertRaises(ValueError):
                retention_history(rows, checkpoints)
