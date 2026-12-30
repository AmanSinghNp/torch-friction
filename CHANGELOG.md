# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `forward_trajectory` warns when the time step is too long for RK4, as `forward` already did.

### Changed
- Python 3.9 or newer is required.

### Fixed
- `a`, `b`, `Dc` and `V0` must be finite and positive, and `dt` must be finite and positive. A zero or negative `V0` or a NaN `dt` used to give NaN friction without an error.
- Negative velocities raise `ValueError` in `forward_trajectory`, as in `forward`.
- `examples/inverse_problem_demo.py` recovers `a`, `b` and `Dc`.

## [0.1.0] - 2026-01-25

- Initial release.
