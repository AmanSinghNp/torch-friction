# torch-friction

**Differentiable Rate-and-State Friction layers for PyTorch.**

This library implements the Rate-and-State friction laws (Dieterich, 1979; Ruina, 1983) using a **Runge-Kutta 4 (RK4)** solver for numerical stability. It is designed for geophysics research where you need to embed physical laws into learnable neural networks.

## Features

*   **Differentiable:** Gradients flow through the ODE solver to physical parameters (`a`, `b`, `Dc`).
*   **Stable:** Uses RK4 integration to handle stiffness in the state evolution equation.
*   **Robust:** Implements **Softplus Parameterization** for physical constants ($a, b, D_c$) to guarantee positivity and prevent divergence during training.

## Installation

```bash
pip install -e .
```

## Usage

```python
import torch
from torch_friction import RateStateLayer

# Initialize the layer
layer = RateStateLayer(mu0=0.6, a=0.015, b=0.02, Dc=0.01)

# Simulating a single step
velocity = torch.tensor([1e-6]) # m/s
state = torch.tensor([0.1])     # current state 'theta'
dt = 0.1                        # time step

friction, next_state = layer(velocity, state, dt)
```

## Simulating Earthquakes

To see the classic "Velocity Step" response (spike and decay), run the core verification test:

```bash
python tests/test_core.py
```

This will verify the instantaneous direct effect and long-term steady state decay against analytical solutions.

## Learning Friction (The Inverse Problem)

Can an AI learn friction parameters from noisy data? Yes. See the example in `examples/inverse_problem_demo.py`:

```bash
python examples/inverse_problem_demo.py
```

This script generates synthetic data with hidden parameters and trains a `RateStateLayer` to discover them from scratch.

## Development

Run tests:
```bash
python -m unittest tests/test_core.py
```

