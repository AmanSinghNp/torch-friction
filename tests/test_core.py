import torch
import unittest
import numpy as np
from torch_friction import RateStateLayer

class TestRateState(unittest.TestCase):
    def setUp(self):
        torch.set_default_dtype(torch.float64)
        self.dt = 0.1
        self.steps = 1000
        self.jump_step = 200
        
    def tearDown(self):
        torch.set_default_dtype(torch.float32)

    def test_velocity_step_aging(self):
        """Verify standard Aging Law response to velocity step."""
        layer = RateStateLayer(law='aging')
        
        velocities = torch.ones(1, self.steps, dtype=torch.float64) * 1e-6
        velocities[0, self.jump_step:] = 1e-5
        
        frictions, _ = layer.forward_trajectory(velocities, self.dt)
        frictions = frictions.detach().numpy()[0] # Batch 0
        
        # Friction jumps with V, before the state has time to change
        mu_pre = frictions[self.jump_step-1]
        mu_post = frictions[self.jump_step]
        
        actual_jump = mu_post - mu_pre
        
        # Theoretical jump: a * ln(V_new/V_old)
        V_old = 1e-6
        V_new = 1e-5
        expected_jump = layer.a.item() * np.log(V_new / V_old)
        
        self.assertTrue(np.isclose(actual_jump, expected_jump, rtol=0.1),
                        f"Direct effect mismatch. Expected {expected_jump}, Got {actual_jump}")

    def test_slip_law_existence(self):
        """Ensure Slip law runs without error."""
        layer = RateStateLayer(law='slip')
        v = torch.tensor([1e-6], dtype=torch.float64)
        theta = torch.tensor([0.1], dtype=torch.float64)
        f, next_theta = layer(v, theta, 0.1)
        self.assertTrue(torch.isfinite(f))
        self.assertTrue(torch.isfinite(next_theta))

if __name__ == '__main__':
    unittest.main()
