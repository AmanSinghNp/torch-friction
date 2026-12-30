import math
import unittest
import warnings

import torch

from torch_friction import FrictionLayer


class TestBadInput(unittest.TestCase):
    def test_dt_must_be_finite_and_positive(self):
        layer = FrictionLayer()
        velocity = torch.tensor([1e-6])
        for dt in (0.0, -1.0, math.nan, math.inf, torch.tensor(math.nan)):
            with self.subTest(dt=dt):
                with self.assertRaises(ValueError):
                    layer(velocity, torch.tensor([1.0]), dt)
                with self.assertRaises(ValueError):
                    layer.forward_trajectory(velocity, dt)

    def test_reference_velocity_must_be_finite_and_positive(self):
        for V0 in (0.0, -1e-6, math.nan, math.inf):
            with self.subTest(V0=V0), self.assertRaises(ValueError):
                FrictionLayer(V0=V0)

    def test_both_entry_points_warn_about_a_long_time_step(self):
        layer = FrictionLayer(Dc=0.01)
        velocity = torch.tensor([1e-3])  # slides Dc in 10 s
        with self.assertWarnsRegex(UserWarning, "Instability"):
            layer(velocity, torch.tensor([10.0]), 6.0)
        with self.assertWarnsRegex(UserWarning, "Instability"):
            layer.forward_trajectory(velocity, 6.0)

    def test_no_warning_for_a_short_time_step(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            FrictionLayer(Dc=0.01).forward_trajectory(torch.tensor([1e-3]), 1.0)


if __name__ == "__main__":
    unittest.main()
