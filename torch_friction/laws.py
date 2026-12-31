import torch
import torch.nn as nn

from .utils import soft_clamp


class RateStateLaw(nn.Module):
    """
    Base class for the evolution of the state variable theta.

    A law gives the rate of change of theta, and the exact change over a time step in which the
    velocity stays constant.
    """

    def forward(self, _t: float, theta: torch.Tensor, velocity: torch.Tensor, Dc: torch.Tensor) -> torch.Tensor:
        """Return d_theta / dt."""
        raise NotImplementedError

    def step(self, theta: torch.Tensor, velocity: torch.Tensor, dt: float, Dc: torch.Tensor) -> torch.Tensor:
        """Return theta after dt at constant velocity. theta and velocity must be positive."""
        raise NotImplementedError


class DieterichLaw(RateStateLaw):
    """
    Dieterich (Aging) Law:
    d_theta / dt = 1 - (V * theta / Dc)
    """

    def forward(self, _t: float, theta: torch.Tensor, velocity: torch.Tensor, Dc: torch.Tensor) -> torch.Tensor:
        return 1.0 - (velocity * theta / (Dc + 1e-12))

    def step(self, theta: torch.Tensor, velocity: torch.Tensor, dt: float, Dc: torch.Tensor) -> torch.Tensor:
        # theta relaxes exponentially to Dc / V. Written so that it becomes theta + dt as V goes to 0.
        slip = velocity * dt / Dc
        return theta * torch.exp(-slip) - dt * torch.expm1(-slip) / slip


class RuinaLaw(RateStateLaw):
    """
    Ruina (Slip) Law:
    d_theta / dt = - (V * theta / Dc) * ln(V * theta / Dc)
    """

    def forward(self, _t: float, theta: torch.Tensor, velocity: torch.Tensor, Dc: torch.Tensor) -> torch.Tensor:
        # The clamp keeps the logarithm finite when theta or V is zero
        term = soft_clamp((velocity * theta / Dc) + 1e-12)
        return -1.0 * term * torch.log(term)

    def step(self, theta: torch.Tensor, velocity: torch.Tensor, dt: float, Dc: torch.Tensor) -> torch.Tensor:
        # ln(V theta / Dc) relaxes exponentially to 0, which is theta = Dc / V
        steady = Dc / velocity
        return steady * torch.exp(torch.log(theta / steady) * torch.exp(-velocity * dt / Dc))
