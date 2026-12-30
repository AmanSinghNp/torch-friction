# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `SpringSlider` simulates repeating earthquakes on a fault, with an adaptive solver that gradients flow through. `examples/earthquake_cycle.py` shows it.

### Changed
- Each time step uses the exact solution of the state evolution law for constant velocity instead of RK4. Any `dt` is stable, and the instability warning is gone. `FrictionLayer.rk4_step` was removed.
- Python 3.9 or newer is required.

### Fixed
- `a`, `b`, `Dc` and `V0` must be finite and positive, and `dt` must be finite and positive. A zero or negative `V0` or a NaN `dt` used to give NaN friction without an error.
- Negative velocities raise `ValueError` in `forward_trajectory`, as in `forward`.
- `examples/inverse_problem_demo.py` recovers `a`, `b` and `Dc`.

## [0.1.0] - 2026-01-25

- Initial release.
