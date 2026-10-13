import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from torch_friction import FrictionLayer
import os

# --- Reproducibility Fix ---
torch.manual_seed(42)

# 1. THE TEACHER (True Physics)
# We hide the true parameters here. The AI must find them.
true_a = 0.015
true_b = 0.020
true_Dc = 0.010
teacher_layer = FrictionLayer(a=true_a, b=true_b, Dc=true_Dc)

# Generate Synthetic Data (Velocity Step)
steps = 1000
dt = 0.1
velocities = torch.ones(steps) * 1e-6
velocities[200:] = 1e-5 # The jump

# Run the Teacher to get the "Target" data
target_friction = []
state = teacher_layer.Dc / velocities[0] # Steady state init
with torch.no_grad():
    for t in range(steps):
        f, state = teacher_layer(velocities[t], state, dt)
        # Add some noise to make it realistic
        noise = torch.randn(()) * 0.0001  # scalar, to match the scalar friction f
        target_friction.append(f + noise)
target_friction = torch.stack(target_friction)

# 2. THE STUDENT (The AI Model)
# We initialize it with WRONG guesses.
student_layer = FrictionLayer(a=0.010, b=0.010, Dc=0.020) # Totally wrong
optimizer = optim.Adam(student_layer.parameters(), lr=0.001)

print(f"Start: a={student_layer.a.item():.4f}, b={student_layer.b.item():.4f}")

# 3. THE TRAINING LOOP
loss_history = []
epochs = 150

# Prepare velocity sequence as batch-first tensor [1, steps]
velocities_batch = velocities.unsqueeze(0)  # [1, steps]

for epoch in range(epochs):
    optimizer.zero_grad()
    
    # Forward Pass: The Student tries to predict friction using optimized trajectory method
    # This is more efficient than single-step loops
    predictions, _ = student_layer.forward_trajectory(velocities_batch, dt)
    predictions = predictions.squeeze(0)  # [steps] - remove batch dimension
    
    # Calculate Loss (MSE)
    loss = (predictions - target_friction).pow(2).mean()
    
    # Backward Pass (The Magic of Differentiable Physics)
    loss.backward()
    optimizer.step()
    
    loss_history.append(loss.item())
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss {loss.item():.8f} | "
              f"a_est={student_layer.a.item():.4f} (True {true_a})")

# 4. RESULTS
print("--- Final Discovery ---")
print(f"True Parameters: a={true_a}, b={true_b}, Dc={true_Dc}")
print(f"AI Discovered:   a={student_layer.a.item():.4f}, b={student_layer.b.item():.4f}, Dc={student_layer.Dc.item():.4f}")

# Plot
plt.figure(figsize=(10,4))
plt.plot(target_friction.detach(), label='Noisy Data (Teacher)', alpha=0.5)
plt.plot(predictions.detach(), label='AI Prediction (Student)', color='red', linestyle='--')
plt.title("Inverse Problem: AI Learning Friction Laws from Data")
plt.legend()

# Save the plot instead of showing it
output_path = os.path.join(os.getcwd(), 'inverse_problem_result.png')
plt.savefig(output_path)
print(f"Plot saved to {output_path}")
