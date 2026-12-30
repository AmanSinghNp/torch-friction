"""The inverse problem example recovers the parameters it hides."""
import importlib.util
import unittest
from pathlib import Path

import torch

from torch_friction import FrictionLayer

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "inverse_problem_demo.py"


class TestInverseProblem(unittest.TestCase):
    def test_recovers_a_b_and_dc_from_noisy_data(self):
        spec = importlib.util.spec_from_file_location("inverse_problem_demo", EXAMPLE)
        demo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(demo)
        torch.manual_seed(0)
        velocities, dt = demo.velocity_step()
        with torch.no_grad():
            clean = demo.simulate(FrictionLayer(**demo.TRUE), velocities, dt)
            observed = clean + demo.NOISE * torch.randn_like(clean)
        layer = demo.fit(observed, velocities, dt, verbose=False)
        for name, true in demo.TRUE.items():
            found = getattr(layer, name).item()
            self.assertLess(abs(found - true) / true, 0.03, f"{name}: found {found}, true {true}")


if __name__ == "__main__":
    unittest.main()
