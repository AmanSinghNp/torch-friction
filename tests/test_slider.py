import math
import unittest

import torch

from torch_friction import FrictionLayer, SpringSlider

YEAR = 365.25 * 86400


def slider(a=0.010, b=0.015, softness=0.3, law='aging', **kwargs):
    """A fault whose spring is `softness` times the critical stiffness."""
    critical = 0.005 * 50e6 / 0.01
    friction = FrictionLayer(a=a, b=b, Dc=0.01, law=law)
    return SpringSlider(friction, softness * critical, normal_stress=50e6, **kwargs)


class TestSpringSlider(unittest.TestCase):
    def test_soft_spring_gives_regular_earthquakes(self):
        for law in ('aging', 'slip'):
            with self.subTest(law=law), torch.no_grad():
                model = slider(law=law)
                result = model(100 * YEAR, tolerance=1e-5)
                events = result.events()
                self.assertEqual(len(events), 4)
                gaps = [b.start - a.start for a, b in zip(events[1:], events[2:])]
                self.assertAlmostEqual(gaps[0] / gaps[1], 1.0, places=3)
                for event, gap in zip(events[1:], gaps):
                    # Most of the plate motion is released in earthquakes, the rest by slow slip
                    self.assertAlmostEqual(event.slip / (gap * model.plate_velocity), 0.87, delta=0.05)
                    self.assertAlmostEqual(event.stress_drop / (event.slip * model.stiffness), 1.0, delta=0.02)
                    self.assertGreater(event.peak_velocity, 0.1)
                    self.assertLess(event.duration, 60)

    def test_stiff_spring_and_strengthening_fault_only_creep(self):
        for model in (slider(softness=1.2), slider(a=0.02)):
            with self.subTest(stiffness=model.stiffness), torch.no_grad():
                result = model(100 * YEAR)
                self.assertEqual(result.events(), [])
                self.assertAlmostEqual(result.velocity[-1].item() / 1e-9, 1.0, places=2)

    def test_critical_stiffness(self):
        self.assertAlmostEqual(slider().critical_stiffness.item(), 2.5e7, delta=1)
        self.assertLess(slider(a=0.02).critical_stiffness.item(), 0)

    def test_forces_balance(self):
        with torch.no_grad():
            model = slider()
            r = model(40 * YEAR)
        spring = model.stiffness * (model.plate_velocity * r.time - r.slip)
        strength = r.stress - r.stress[0] + model.radiation_damping * (r.velocity - r.velocity[0])
        # The stress drop of an event is about 6 MPa
        self.assertLess((spring - strength).abs().max().item(), 100.0)
        self.assertEqual(r.time[-1].item(), 40 * YEAR)

    def test_gradient_matches_finite_differences(self):
        def stress(b):
            model = slider(b=b)
            return model, model(5 * YEAR, tolerance=1e-9).stress[-1] / 1e6

        model, value = stress(0.015)
        value.backward()
        raw = model.friction._b
        gradient = raw.grad.item() / torch.sigmoid(raw).item()  # b = softplus(raw)
        with torch.no_grad():
            expected = (stress(0.015 + 1e-6)[1] - stress(0.015 - 1e-6)[1]).item() / 2e-6
        self.assertLess(abs(gradient / expected - 1), 1e-2)

    def test_bad_input(self):
        friction = FrictionLayer()
        for value in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    SpringSlider(friction, value, 50e6)
                with self.assertRaises(ValueError):
                    SpringSlider(friction, 1e6, value)
                with self.assertRaises(ValueError):
                    slider()(value)
                with self.assertRaises(ValueError):
                    slider()(1.0, initial_velocity=value)
        for tolerance in (0.0, math.nan):
            with self.assertRaises(ValueError):
                slider()(1.0, tolerance=tolerance)

    def test_too_few_steps_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "max_steps"), torch.no_grad():
            slider()(100 * YEAR, max_steps=10)


if __name__ == '__main__':
    unittest.main()
