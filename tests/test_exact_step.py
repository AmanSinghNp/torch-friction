import unittest
import warnings

import torch
from torch.autograd import gradcheck

from torch_friction import FrictionLayer


def reference(layer, velocity, theta, dt, steps):
    """Integrate the law's own rate with many tiny midpoint steps."""
    h = dt / steps
    velocity, Dc = torch.tensor(velocity, dtype=torch.float64), layer.Dc.detach()
    theta = torch.tensor(theta, dtype=torch.float64)
    for _ in range(steps):
        half = theta + 0.5 * h * layer.physics(0.0, theta, velocity, Dc)
        theta = theta + h * layer.physics(0.0, half, velocity, Dc)
    return theta


class TestExactStep(unittest.TestCase):
    def test_matches_the_differential_equation(self):
        for law in ('aging', 'slip'):
            layer = FrictionLayer(law=law, Dc=0.01)
            # Slides 3 Dc in one step, starting ten times too strong and ten times too weak
            for theta in (100.0, 1.0):
                with self.subTest(law=law, theta=theta):
                    _, after = layer(torch.tensor([1e-3]), torch.tensor([theta]), 30.0)
                    expected = reference(layer, 1e-3, theta, 30.0, steps=20_000)
                    torch.testing.assert_close(after[0], expected, rtol=1e-5, atol=0.0)

    def test_a_long_step_reaches_steady_state(self):
        for law in ('aging', 'slip'):
            with self.subTest(law=law), warnings.catch_warnings():
                warnings.simplefilter("error")
                layer = FrictionLayer(law=law, Dc=0.01)
                velocity = torch.tensor([1e-6, 1e-3, 1.0, 100.0], dtype=torch.float64)
                _, after = layer(velocity, torch.full((4,), 0.5), 1e9)
                torch.testing.assert_close(after, 0.01 / velocity, rtol=1e-9, atol=0.0)

    def test_result_does_not_depend_on_the_number_of_steps(self):
        for law in ('aging', 'slip'):
            with self.subTest(law=law):
                layer = FrictionLayer(law=law)
                start = torch.tensor(5.0)
                coarse = layer.forward_trajectory(torch.full((1,), 1e-3), 12.0, start)[1][-1]
                fine = layer.forward_trajectory(torch.full((600,), 1e-3), 0.02, start)[1][-1]
                torch.testing.assert_close(coarse, fine, rtol=1e-10, atol=0.0)

    def test_state_grows_with_time_when_the_fault_stands_still(self):
        _, after = FrictionLayer(law='aging')(torch.tensor([0.0]), torch.tensor([2.0]), 5.0)
        self.assertAlmostEqual(after.item(), 7.0, places=6)

    def test_gradients_through_long_and_short_steps(self):
        for law in ('aging', 'slip'):
            layer = FrictionLayer(law=law)
            for dt in (1e-3, 5.0):
                with self.subTest(law=law, dt=dt):
                    velocity = torch.tensor([0.01], dtype=torch.float64, requires_grad=True)
                    state = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
                    self.assertTrue(gradcheck(lambda v, s: layer(v, s, dt), (velocity, state)))


if __name__ == '__main__':
    unittest.main()
