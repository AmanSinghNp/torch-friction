"""A block pulled by a spring: the simplest model of repeating earthquakes."""
import math
from dataclasses import dataclass
from typing import List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn

from .layers import FrictionLayer

# Dormand-Prince 5(4) coefficients: stages, 5th order weights, and 5th minus 4th order weights
_STAGES = (
    (1 / 5,),
    (3 / 40, 9 / 40),
    (44 / 45, -56 / 15, 32 / 9),
    (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
    (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
    (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84),
)
_ERROR = (71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)


class SlipEvent(NamedTuple):
    """One earthquake of a simulation, in SI units."""

    start: float
    duration: float
    slip: float
    stress_drop: float
    peak_velocity: float


@dataclass
class SliderResult:
    """Time series of a simulation, one value per solver step. Steps are short during slip."""

    time: torch.Tensor
    slip: torch.Tensor
    velocity: torch.Tensor
    state: torch.Tensor
    friction: torch.Tensor
    stress: torch.Tensor

    def events(self, threshold: float = 1e-3) -> List[SlipEvent]:
        """Earthquakes: the periods in which the block moves faster than threshold (m/s).

        A period that the start or the end of the simulation cuts off is left out.
        """
        fast = (self.velocity > threshold).tolist()
        edges = [i for i in range(1, len(fast)) if fast[i] != fast[i - 1]]
        if fast[0]:
            edges = edges[1:]
        found = []
        for first, end in zip(edges[::2], edges[1::2]):
            before = first - 1
            found.append(SlipEvent(
                start=self.time[first].item(),
                duration=(self.time[end] - self.time[first]).item(),
                slip=(self.slip[end] - self.slip[before]).item(),
                stress_drop=(self.stress[before] - self.stress[end]).item(),
                peak_velocity=self.velocity[first:end].max().item(),
            ))
        return found


class SpringSlider(nn.Module):
    """
    A block on a rate-and-state fault, pulled through a spring at a steady plate velocity.

    With a < b and a spring softer than `critical_stiffness`, the block sticks for a long time and
    then slips suddenly, again and again. With a stiffer spring, or a > b, it creeps.

    Args:
        friction: The friction law. Its a, b, Dc and mu0 receive gradients.
        stiffness: Spring stiffness (Pa/m).
        normal_stress: Effective normal stress (Pa).
        plate_velocity: Velocity of the far end of the spring (m/s).
        radiation_damping: Stress carried away by seismic waves per unit velocity (Pa s/m), which
            limits how fast the block can slip. The default is G / (2 c) for crustal rock with
            G = 30 GPa and a shear wave velocity c of 3 km/s.
    """

    def __init__(
        self,
        friction: FrictionLayer,
        stiffness: float,
        normal_stress: float,
        plate_velocity: float = 1e-9,
        radiation_damping: float = 5e6,
    ):
        super().__init__()
        for name, value in (
            ('stiffness', stiffness),
            ('normal_stress', normal_stress),
            ('plate_velocity', plate_velocity),
            ('radiation_damping', radiation_damping),
        ):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive, got {value}")
        self.friction = friction
        self.stiffness = stiffness
        self.normal_stress = normal_stress
        self.plate_velocity = plate_velocity
        self.radiation_damping = radiation_damping

    @property
    def critical_stiffness(self) -> torch.Tensor:
        """Stiffness below which steady sliding is unstable, (b - a) sigma / Dc (Pa/m).

        Negative if a > b: such a fault is stable with any spring.
        """
        f = self.friction
        return (f.b - f.a) * self.normal_stress / f.Dc

    def _rates(self, y: torch.Tensor, a, b, Dc) -> torch.Tensor:
        """Time derivatives of ln V, ln theta and slip / Dc."""
        velocity, theta = torch.exp(y[0]), torch.exp(y[1])
        theta_rate = self.friction.physics(0.0, theta, velocity, Dc) / theta
        # From d/dt of: spring force = sigma mu(V, theta) + eta V
        velocity_rate = (
            self.stiffness * (self.plate_velocity - velocity) - self.normal_stress * b * theta_rate
        ) / (self.normal_stress * a + self.radiation_damping * velocity)
        return torch.stack((velocity_rate, theta_rate, velocity / Dc))

    def forward(
        self,
        duration: float,
        initial_velocity: Optional[float] = None,
        tolerance: float = 1e-6,
        max_steps: int = 100_000,
    ) -> SliderResult:
        """
        Simulate `duration` seconds, starting at steady state.

        Args:
            duration: Length of the simulation (s).
            initial_velocity: Starting velocity (m/s). The default is twice the plate velocity,
                because at exactly the plate velocity nothing would ever change.
            tolerance: Largest error per step, relative for velocity and state, and in units of
                Dc for slip.
            max_steps: Raises RuntimeError if the simulation needs more steps than this.
        """
        if not (math.isfinite(duration) and duration > 0):
            raise ValueError(f"duration must be positive, got {duration}")
        if not tolerance > 0:
            raise ValueError(f"tolerance must be positive, got {tolerance}")
        velocity = 2 * self.plate_velocity if initial_velocity is None else initial_velocity
        if not (math.isfinite(velocity) and velocity > 0):
            raise ValueError(f"initial_velocity must be positive, got {velocity}")

        f = self.friction
        a, b, Dc = f.a, f.b, f.Dc
        start = torch.log(torch.as_tensor(velocity, dtype=Dc.dtype, device=Dc.device))
        y = torch.stack((start, torch.log(Dc) - start, torch.zeros_like(start)))

        time, step = 0.0, 1e-3 * Dc.item() / velocity
        times, values = [time], [y]
        rate = self._rates(y, a, b, Dc)
        for _ in range(max_steps):
            step = min(step, duration - time)
            y_new, rate_new, error = self._try_step(y, rate, step, a, b, Dc)
            if error <= tolerance:
                time, y, rate = time + step, y_new, rate_new
                times.append(time)
                values.append(y)
                if time >= duration * (1 - 1e-12):
                    break
            # Standard controller for a 5th order method. NaN compares false, so it halves.
            factor = 0.9 * (tolerance / max(error, 1e-30)) ** 0.2 if error < math.inf else 0.2
            step *= min(5.0, max(0.2, factor))
        else:
            raise RuntimeError(
                f"Reached {time:.4g} s of {duration:.4g} s after {max_steps} steps. "
                "Raise max_steps or tolerance."
            )

        y = torch.stack(values)
        velocity, theta = torch.exp(y[:, 0]), torch.exp(y[:, 1])
        friction = f._friction(velocity, theta, a, b, Dc)
        return SliderResult(
            time=torch.tensor(times, dtype=y.dtype, device=y.device),
            slip=y[:, 2] * Dc,
            velocity=velocity,
            state=theta,
            friction=friction,
            stress=self.normal_stress * friction,
        )

    def _try_step(self, y, rate, step, a, b, Dc) -> Tuple[torch.Tensor, torch.Tensor, float]:
        rates = [rate]
        for weights in _STAGES:
            y_new = y + step * sum(w * r for w, r in zip(weights, rates) if w)
            rates.append(self._rates(y_new, a, b, Dc))
        # The last stage is the 5th order solution itself, so its rate starts the next step
        with torch.no_grad():
            error = (step * sum(w * r for w, r in zip(_ERROR, rates) if w)).abs().max().item()
        return y_new, rates[-1], error if math.isfinite(error) else math.inf
