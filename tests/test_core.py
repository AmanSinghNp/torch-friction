import torch
import matplotlib.pyplot as plt
import os
import numpy as np

# --- 1. IMPORT FIX: Use the installed package to verify structure ---
from torch_friction import RateStateLayer

# 2. Setup
# We use float64 for the test validation to ensure numerical precision
torch.set_default_dtype(torch.float64) 

layer = RateStateLayer()
dt = 0.1  # Time step (seconds)
steps = 100000 
jump_step = 200

# 3. Create Synthetic Data: A sudden jump in velocity
velocities = torch.ones(steps) * 1e-6 
velocities[jump_step:] = 1e-5 # Jump to 10x speed

# 4. Initialize State (theta)
# Steady state init: theta = Dc / V
current_theta = layer.Dc / velocities[0] 

# 5. Run Simulation
friction_history = []
theta_history = []

print(f"Running simulation for {steps} steps...")
for t in range(steps):
    V = velocities[t]
    
    # Pass through our Physics Layer
    mu, next_theta = layer(V, current_theta, dt)
    
    # Store and update
    friction_history.append(mu.item())
    theta_history.append(next_theta.item())
    current_theta = next_theta

# 6. Quantitative Verification
print("\n--- Physics Verification ---")

# --- FIX: Strict Direct Effect Check ---
# We calculate what the friction *should* be if theta was held perfectly constant.
# This isolates the "Direct Effect" (a * ln(V/V0)) from the "Evolution Effect".

# Grab the state just before the jump
theta_pre_jump = theta_history[jump_step - 1]
V_old = velocities[jump_step - 1]
V_new = velocities[jump_step]

# Manually calculate friction using the Constitutive Law (No evolution)
# mu = mu0 + a*ln(V/V0) + b*ln(theta*V0/Dc)
def calculate_pure_friction(v_input, theta_input):
    term1 = layer.a.item() * np.log(v_input / layer.V0.item())
    term2 = layer.b.item() * np.log(theta_input * layer.V0.item() / layer.Dc.item())
    return layer.mu0.item() + term1 + term2

mu_theoretical_pre = calculate_pure_friction(V_old, theta_pre_jump)
mu_theoretical_post = calculate_pure_friction(V_new, theta_pre_jump)

expected_jump = mu_theoretical_post - mu_theoretical_pre
simulated_peak = friction_history[jump_step]
mu_before = friction_history[jump_step - 1]
actual_jump = simulated_peak - mu_before

print(f"Direct Effect (Jump):")
print(f"  Theoretical Pure Jump: {expected_jump:.6f}")
print(f"  Simulated Jump:        {actual_jump:.6f}")
print(f"  (Difference due to 1 timestep of RK4 decay): {abs(expected_jump - actual_jump):.8f}")

# Assertion: The simulated jump should be very close to the theoretical pure jump
# We allow a small tolerance because the simulation *does* evolve theta by 'dt' in that first step.
assert np.isclose(actual_jump, expected_jump, rtol=0.01), "Direct effect jump failed!"


# --- Steady State Check (Unchanged) ---
# Delta_mu_inf = (a - b) * ln(V2 / V1)
expected_steady_change = (layer.a.item() - layer.b.item()) * np.log(V_new / V_old)
mu_steady_start = friction_history[0] 
mu_steady_end = friction_history[-1] 
actual_steady_change = mu_steady_end - mu_steady_start

print(f"\nSteady State (Long Term):")
print(f"  Expected Change: {expected_steady_change:.6f}")
print(f"  Actual Change:   {actual_steady_change:.6f}")

assert np.isclose(actual_steady_change, expected_steady_change, rtol=0.01), "Steady state decay failed!"

print("\n>>> PHYSICS VERIFICATION PASSED <<<")

# 7. Visualize
plt.figure(figsize=(10, 6))
plt.plot(friction_history, label='Modeled Friction', color='red', linewidth=2)
plt.axvline(x=jump_step, color='black', linestyle='--', label='Velocity Jump')
plt.title(f"Rate-and-State Response (Steps={steps}, dt={dt}s)")
plt.ylabel("Friction Coefficient")
plt.xlabel("Time Steps")
plt.legend()
plt.grid(True, alpha=0.3)

# Save the plot
output_path = os.path.join(os.getcwd(), 'velocity_step_long_run.png')
plt.savefig(output_path)
print(f"Plot saved to {output_path}")
