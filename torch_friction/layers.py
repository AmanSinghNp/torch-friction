import math
import warnings
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .laws import DieterichLaw, RuinaLaw
from .utils import robust_inv_softplus, soft_clamp


def _positive_dt(dt: Union[float, torch.Tensor]) -> float:
    """Return dt as a float, or raise ValueError unless it is finite and positive."""
    dt = float(dt)
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError(f"Time step dt must be positive, got {dt}")
    return dt


class FrictionLayer(nn.Module):
    """
    Rate-and-state friction with learnable parameters.

    friction = mu0 + a ln(V / V0) + b ln(theta V0 / Dc)

    Args:
        mu0: Friction coefficient at the reference velocity.
        a: Direct effect. Must be positive.
        b: Evolution effect. Must be positive.
        Dc: Characteristic slip distance (m). Must be positive.
        V0: Reference velocity (m/s). Must be positive. Not learned.
        law: How the state evolves: 'aging' (Dieterich) or 'slip' (Ruina).
        seed: If given, seeds PyTorch's global random generator. The layer itself uses no
            random numbers.
    """

    def __init__(
        self,
        mu0: float = 0.6,
        a: float = 0.015,
        b: float = 0.02,
        Dc: float = 0.01,
        V0: float = 1e-6,
        law: str = 'aging',
        seed: Optional[int] = None
    ):
        super().__init__()

        # The softplus inverse needs a, b and Dc > 0, and the logarithms need V0 > 0
        for name, value in (('a', a), ('b', b), ('Dc', Dc), ('V0', V0)):
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"Parameter {name} must be positive, got {value}")

        if seed is not None:
            torch.manual_seed(seed)

        self.law_name = law
        if law == 'aging':
            self.physics = DieterichLaw()
        elif law == 'slip':
            self.physics = RuinaLaw()
        else:
            raise ValueError(f"Unknown law: {law}")

        # a, b and Dc are stored through an inverse softplus, so training cannot make them
        # negative. Everything starts as float64. Call .float() on the layer for float32.
        self._a = nn.Parameter(torch.tensor(robust_inv_softplus(a), dtype=torch.float64))
        self._b = nn.Parameter(torch.tensor(robust_inv_softplus(b), dtype=torch.float64))
        self._Dc = nn.Parameter(torch.tensor(robust_inv_softplus(Dc), dtype=torch.float64))
        self.mu0 = nn.Parameter(torch.tensor(mu0, dtype=torch.float64))

        self.register_buffer('V0', torch.tensor(V0, dtype=torch.float64), persistent=False)

    @property
    def a(self): return F.softplus(self._a)

    @property
    def b(self): return F.softplus(self._b)

    @property
    def Dc(self): return F.softplus(self._Dc)

    def forward(
        self,
        velocity: torch.Tensor,
        state: torch.Tensor,
        dt: Union[float, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Friction after one time step, during which the velocity stays constant.

        The state follows the exact solution of the law, so any dt is stable. Choose dt so that
        the velocity really is close to constant within a step.

        Args:
            velocity: Sliding velocity (m/s). Shape: [B] or [1] for batch size B.
            state: State variable theta (seconds). Shape: [B] or [1], must match velocity batch dimension.
            dt: Time step (seconds). Must be positive. All units must be consistent (e.g. SI).

        Returns:
            Tuple of (friction, next_state) tensors with same batch dimension as inputs.
        """

        dt = _positive_dt(dt)

        # Follow the precision and device of the layer
        target_dtype = self.mu0.dtype
        target_device = self.mu0.device
        velocity = velocity.to(dtype=target_dtype, device=target_device)
        state = state.to(dtype=target_dtype, device=target_device)

        if velocity.shape != state.shape:
            raise ValueError(f"Velocity and state must have matching shapes. Got velocity: {velocity.shape}, state: {state.shape}")
        if (velocity < 0).any():
            raise ValueError("Physics violation: Negative velocity detected.")
        if (state < 0).any():
            warnings.warn(
                "Negative state values detected. These will be clamped to positive values via soft_clamp.",
                stacklevel=2
            )

        Dc = self.Dc

        # Both go into logarithms, so keep them above zero
        V = soft_clamp(velocity)
        theta = soft_clamp(state)

        next_theta = self.physics.step(theta, V, dt, Dc)
        return self._friction(V, next_theta, self.a, self.b, Dc), next_theta

    def _friction(self, V, theta, a, b, Dc):
        """mu0 + a ln(V / V0) + b ln(theta V0 / Dc), for V already above zero."""
        return self.mu0 + a * torch.log(V / self.V0) + b * torch.log(soft_clamp(theta) * self.V0 / Dc)

    def forward_trajectory(
        self,
        velocity_sequence: torch.Tensor,
        dt: Union[float, torch.Tensor],
        initial_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Friction and state over a velocity history, one step of dt per sample.

        Each velocity holds for its whole step. The state follows the exact solution of the law,
        so any dt is stable.

        Args:
            velocity_sequence: Tensor of shape (Batch, Time). Batch-first is enforced.
            dt: Time step (seconds). Must be positive.
            initial_state: Optional starting state (seconds).
                - If scalar: broadcast to all batch elements
                - If 1D with length 1: broadcast to all batch elements
                - If 1D with length matching batch size: used as-is
                - Otherwise: raises ValueError

        Returns:
            Tuple of (frictions, states) tensors of shape (Batch, Time).

        Note: If initial_state is None, this assumes Steady State Initialization
        (theta = Dc / V_init), putting the system in equilibrium at t=0.
        """
        dt = _positive_dt(dt)

        # Follow the precision and device of the layer
        target_dtype = self.mu0.dtype
        target_device = self.mu0.device
        velocity_sequence = velocity_sequence.to(dtype=target_dtype, device=target_device)
        if initial_state is not None:
            initial_state = initial_state.to(dtype=target_dtype, device=target_device)

        if (velocity_sequence < 0).any():
            raise ValueError("Physics violation: Negative velocity detected.")

        # A 1D sequence is a batch of one
        is_1d_input = velocity_sequence.ndim == 1
        if is_1d_input:
            velocity_sequence = velocity_sequence.unsqueeze(0)

        batch_size, steps = velocity_sequence.shape
        if velocity_sequence.numel() == 0:
            empty = velocity_sequence.squeeze(0) if is_1d_input else velocity_sequence
            return empty.clone(), empty.clone()

        a, b, Dc = self.a, self.b, self.Dc

        if initial_state is None:
            # Steady state at the first velocity
            current_state = Dc / soft_clamp(velocity_sequence[:, 0])
        else:
            # Validate initial_state shape
            if initial_state.ndim == 0:
                # Scalar: broadcast to all batch elements
                if batch_size > 1:
                    current_state = initial_state.expand(batch_size)
                else:
                    current_state = initial_state
            elif initial_state.ndim == 1:
                if initial_state.shape[0] == 1:
                    # 1D with length 1: broadcast to all batch elements
                    if batch_size > 1:
                        current_state = initial_state.expand(batch_size)
                    else:
                        current_state = initial_state
                elif initial_state.shape[0] == batch_size:
                    # 1D with length matching batch: use as-is
                    current_state = initial_state
                else:
                    raise ValueError(
                        f"initial_state shape mismatch. Expected scalar, [1], or [{batch_size}], "
                        f"got shape {initial_state.shape}"
                    )
            else:
                raise ValueError(
                    f"initial_state must be scalar or 1D tensor, got shape {initial_state.shape}"
                )

        frictions, states = [], []
        for t_idx in range(steps):
            v = soft_clamp(velocity_sequence[:, t_idx])
            current_state = self.physics.step(soft_clamp(current_state), v, dt, Dc)

            # Friction at the end of the step, as in forward()
            frictions.append(self._friction(v, current_state, a, b, Dc))
            states.append(current_state)

        frictions = torch.stack(frictions, dim=1)
        states = torch.stack(states, dim=1)
        if is_1d_input:
            frictions = frictions.squeeze(0)
            states = states.squeeze(0)

        return frictions, states

    def extra_repr(self) -> str:
        """String representation of physical parameters."""
        return (f"law='{self.law_name}', "
                f"a={self.a.item():.4g}, b={self.b.item():.4g}, "
                f"Dc={self.Dc.item():.4g}, mu0={self.mu0.item():.4g}")

    def freeze_parameters(self, params: List[str]):
        """
        Helper to freeze specific physical parameters for inversion.
        Args:
            params: List of parameter names to freeze (e.g. ['a', 'Dc']).
                    Use public property names ('a', 'b', 'Dc', 'mu0').

        WARNING: Call this BEFORE creating your optimizer. Optimizers typically
        store references to parameters. Freezing afterwards implies the optimizer
        might still track the param but gradients will be None or zero, which works,
        but it's cleaner to freeze before.
        """
        param_map = {
            'a': self._a,
            'b': self._b,
            'Dc': self._Dc,
            'mu0': self.mu0
        }

        for name in params:
            if name not in param_map:
                raise ValueError(f"Unknown parameter: {name}. Valid: {list(param_map.keys())}")
            param_map[name].requires_grad = False

# Backwards compatibility / Alias
RateStateLayer = FrictionLayer
