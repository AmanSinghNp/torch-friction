# torch-friction

**Differentiable Rate-and-State Friction layers for PyTorch.**

This library implements the Rate-and-State friction laws (Dieterich, 1979; Ruina, 1983) as PyTorch layers, and simulates the repeating earthquakes they produce. It is designed for geophysics research where you need to embed physical laws into learnable neural networks.

## Features

*   **Differentiable:** Gradients flow through every time step to the physical parameters (`a`, `b`, `Dc`).
*   **Stable:** Each step uses the exact solution of the state evolution equation, so any time step is stable.
*   **Robust:** Implements **Softplus Parameterization** for physical constants ($a, b, D_c$) to guarantee positivity and prevent divergence during training.
*   **Sequences:** `forward_trajectory` simulates a whole velocity history in one call.
*   **Earthquakes:** `SpringSlider` simulates how a fault sticks for decades and then slips in seconds.

## Installation

```bash
pip install torch-friction

# for development (editable install):
# pip install -e .
```

## Usage

### Single Step
```python
import torch
from torch_friction import FrictionLayer

# Initialize the layer (law='aging' or 'slip')
layer = FrictionLayer(
    mu0=0.6, a=0.015, b=0.02, Dc=0.01, 
    law='slip'
)

# Simulating a single step
velocity = torch.tensor([1e-6]) # m/s
state = torch.tensor([0.1])     # State variable 'theta' (seconds)
dt = 0.1                        # time step (seconds)

friction, next_state = layer(velocity, state, dt)
```

### Trajectory
For simulating long time-series, use `forward_trajectory`:

```python
# Batch=1, Time=1000
velocity_sequence = torch.ones((1, 1000)) * 1e-6 
dt = 0.01

# frictions: [1, 1000], states: [1, 1000]
frictions, states = layer.forward_trajectory(velocity_sequence, dt)
```

## Simulating Earthquakes

`SpringSlider` is the simplest model of a fault: a block pulled through a spring by a plate that moves a few centimetres per year. If the spring is soft enough and `b > a`, the block sticks for decades and then slips in seconds, again and again.

![Stress builds up for about 30 years and drops by 6 MPa in each earthquake](https://raw.githubusercontent.com/AmanSinghNp/torch-friction/main/docs/earthquake_cycle.png)

```python
import torch
from torch_friction import FrictionLayer, SpringSlider

YEAR = 365.25 * 86400
fault = FrictionLayer(a=0.010, b=0.015, Dc=0.01)
model = SpringSlider(fault, stiffness=7.5e6, normal_stress=50e6, plate_velocity=1e-9)  # SI units

with torch.no_grad():
    result = model(150 * YEAR)

for event in result.events():
    print(f"year {event.start / YEAR:.1f}: {event.slip:.2f} m, {event.stress_drop / 1e6:.1f} MPa")
```

`result` holds the time, slip, velocity, state, friction and stress at every solver step. Steps shrink from years to milliseconds during an earthquake. A spring stiffer than `model.critical_stiffness`, or `a > b`, gives steady creep instead.

Leave out `torch.no_grad()` to get gradients with respect to `a`, `b`, `Dc` and `mu0`. Keep such runs to a few earthquakes: small changes in friction shift the date of every later one, so gradients grow with each event.

To print the table and draw the figure:

```bash
python examples/earthquake_cycle.py --plot cycle.png
```

## Learning Friction (The Inverse Problem)

Can an AI learn friction parameters from noisy data? Yes. See the example in `examples/inverse_problem_demo.py`:

```bash
python examples/inverse_problem_demo.py
```

The script simulates a noisy laboratory experiment, starts from wrong values, and fits the friction law to the data:

```text
       start   found    true
a     0.0100  0.0150  0.0150
b     0.0100  0.0200  0.0200
Dc    0.0200  0.0100  0.0100
```

The experiment has to slide far enough. `b` and `Dc` only show up while friction evolves to its new level, which takes several `Dc` of slip. With less than one `Dc` of slip after the velocity step, only `a` can be recovered.

### Advanced Usage: Freezing Parameters

When solving inverse problems, you may want to freeze some parameters while learning others. Use `freeze_parameters()`:

```python
import torch
from torch_friction import FrictionLayer

layer = FrictionLayer(a=0.015, b=0.02, Dc=0.01)

# Freeze 'a' and 'Dc', only learn 'b' and 'mu0'
layer.freeze_parameters(['a', 'Dc'])

# IMPORTANT: Call freeze_parameters BEFORE creating optimizer
optimizer = torch.optim.Adam(layer.parameters(), lr=0.001)

# Now only 'b' and 'mu0' will be updated during training
```

Valid parameter names: `'a'`, `'b'`, `'Dc'`, `'mu0'`.

## Works with

| Tool | What it does |
| :-- | :-- |
| [fast-trigger](https://github.com/AmanSinghNp/fast-trigger) | Finds possible arrivals in recordings |
| [Breccia](https://github.com/AmanSinghNp/breccia) | Turns recordings or arrivals into located earthquakes. Uses fast-trigger |
| [Basalt](https://github.com/AmanSinghNp/Basalt) | Removes noise from dense array recordings |
| [seismic-linter](https://github.com/AmanSinghNp/seismic-linter) | Finds future data leaking into earthquake forecasting code |

## Development

Run all tests:
```bash
python -m unittest discover tests
```

Or with pytest (used by CI):
```bash
python -m pytest tests
```

Or run specific test files:
```bash
python -m unittest tests/test_edge_cases.py
```

## License

MIT. See [LICENSE](LICENSE).

## Citation

If you use this library in your research, please cite:

```bibtex
@software{torch_friction_2026,
  author       = {Singh, Aman},
  title        = {AmanSinghNp/torch-friction: v0.1.0 - Initial Release of torch-friction},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {v0.1.0},
  doi          = {10.5281/zenodo.18366445},
  url          = {https://doi.org/10.5281/zenodo.18366445}
}
```

Singh, A. (2026). AmanSinghNp/torch-friction: v0.1.0 - Initial Release of torch-friction (v0.1.0). Zenodo. https://doi.org/10.5281/zenodo.18366445
