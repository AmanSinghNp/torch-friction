import torch
import unittest
import numpy as np
from torch_friction import RateStateLayer

class TestRateState(unittest.TestCase):
    def setUp(self):
        # Use Double precision for verification
        torch.set_default_dtype(torch.float64)
        self.dt = 0.1
        self.steps = 100000 
        self.jump_step = 200
        
    def tearDown(self):
        torch.set_default_dtype(torch.float32)

    def test_velocity_step_aging(self):
        """Verify standard Aging Law response to velocity step."""
        layer = RateStateLayer(law='aging')
        
        # Create Data
        velocities = torch.ones(self.steps) * 1e-6
        velocities[self.jump_step:] = 1e-5
        
        # Use new trajectory method
        frictions, states = layer.forward_trajectory(velocities, self.dt)
        frictions = frictions.detach().numpy()
        
        # 1. Direct Effect Check
        # Calculate theoretical jump on fixed state
        V_old = 1e-6
        V_new = 1e-5
        theta_pre = states[self.jump_step-1].item()
        
        def calc_friction(v, theta):
             return layer.mu0.item() + \
                    layer.a.item() * np.log(v / layer.V0.item()) + \
                    layer.b.item() * np.log(theta * layer.V0.item() / layer.Dc.item())

        mu_pre = calc_friction(V_old, theta_pre)
        mu_post = calc_friction(V_new, theta_pre)
        expected_jump = mu_post - mu_pre
        
        actual_jump = frictions[self.jump_step] - frictions[self.jump_step-1]
        
        self.assertTrue(np.isclose(actual_jump, expected_jump, rtol=0.01),
                        f"Direct effect mismatch. Expected {expected_jump}, Got {actual_jump}")

        # 2. Steady State Check
        # Delta_mu = (a - b) * ln(V2/V1)
        expected_total_change = (layer.a.item() - layer.b.item()) * np.log(V_new / V_old)
        actual_total_change = frictions[-1] - frictions[0]
        
        self.assertTrue(np.isclose(actual_total_change, expected_total_change, rtol=0.01),
                        f"Steady state mismatch. Expected {expected_total_change}, Got {actual_total_change}")
                        
    def test_slip_law_existence(self):
        """Ensure Slip law runs without error."""
        layer = RateStateLayer(law='slip')
        v = torch.tensor([1e-6])
        theta = torch.tensor([0.1])
        f, next_theta = layer(v, theta, 0.1)
        self.assertTrue(torch.isfinite(f))
        self.assertTrue(torch.isfinite(next_theta))

    def test_batch_processing(self):
        """Verify forward_trajectory handles batches."""
        layer = RateStateLayer()
        batch_size = 5
        steps = 100
        velocities = torch.ones(batch_size, steps) * 1e-6
        
        f, theta = layer.forward_trajectory(velocities, 0.1)
        
        self.assertEqual(f.shape, (batch_size, steps))
        self.assertEqual(theta.shape, (batch_size, steps))

if __name__ == '__main__':
    unittest.main()
