import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import warnings
from typing import Tuple, Optional, Union

class RateStateLayer(nn.Module):
    # Class-level constant for numerical stability
    EPSILON = 1e-12

    def __init__(
        self, 
        mu0: float = 0.6, 
        a: float = 0.015, 
        b: float = 0.02, 
        Dc: float = 0.01, 
        V0: float = 1e-6,
        law: str = 'aging'
    ):
        """
        Initializes the Rate-and-State Friction Layer.
        
        Args:
            mu0 (float): Reference friction coefficient.
            a (float): Direct effect parameter (empirical).
            b (float): Evolution effect parameter (empirical).
            Dc (float): Critical slip distance (meters).
            V0 (float): Reference velocity (m/s).
            law (str): State evolution law. 'aging' (Dieterich) or 'slip' (Ruina).
        """
        super().__init__()
        
        if law not in ['aging', 'slip']:
            raise ValueError(f"Unknown friction law: {law}. Supported: 'aging', 'slip'")
        self.law = law
        
        # Micro-Opt: Use as_tensor to avoid unnecessary copies and preserve device
        self.mu0 = nn.Parameter(torch.as_tensor(mu0, dtype=torch.float32))
        
        # Helper to safely initialize softplus parameters
        def robust_inv_softplus(x):
            if isinstance(x, torch.Tensor):
                x_val = x.item()
            else:
                x_val = float(x)
            
            if x_val <= 0:
                raise ValueError(f"Initial parameter must be positive for softplus, got {x_val}")
            
            return math.log(math.exp(x_val) - 1.0)
            
        self._a = nn.Parameter(torch.as_tensor(robust_inv_softplus(a)))
        self._b = nn.Parameter(torch.as_tensor(robust_inv_softplus(b)))
        self._Dc = nn.Parameter(torch.as_tensor(robust_inv_softplus(Dc)))
        
        # V0 is usually fixed, not learned
        self.register_buffer('V0', torch.as_tensor(V0))

    @property
    def a(self) -> torch.Tensor:
        return F.softplus(self._a)

    @property
    def b(self) -> torch.Tensor:
        return F.softplus(self._b)

    @property
    def Dc(self) -> torch.Tensor:
        return F.softplus(self._Dc)

    def extra_repr(self) -> str:
        """String representation of physical parameters."""
        return (f"law='{self.law}', "
                f"a={self.a.item():.4f}, "
                f"b={self.b.item():.4f}, "
                f"Dc={self.Dc.item():.4f}, "
                f"mu0={self.mu0.item():.2f}")

    def _calc_derivative(self, theta_val: torch.Tensor, v_val: torch.Tensor, Dc: torch.Tensor) -> torch.Tensor:
        """
        Internal derivative calculation (hoisted out of closure).
        d_theta / dt
        """
        # Gradient-Safe Clamp
        theta_safe = F.relu(theta_val) + self.EPSILON
        
        if self.law == 'aging':
            # Dieterich Law: d_theta/dt = 1 - (V * theta / Dc)
            return 1.0 - (v_val * theta_safe / Dc)
        elif self.law == 'slip':
            # Ruina Slip Law: d_theta/dt = - (V * theta / Dc) * ln(V * theta / Dc)
            term = (v_val * theta_safe / Dc)
            term = F.relu(term) + self.EPSILON
            return -1.0 * term * torch.log(term)
        else:
            return torch.zeros_like(theta_val)

    def _forward_impl(
        self,
        velocity: torch.Tensor,
        state_theta: torch.Tensor,
        dt: Union[float, torch.Tensor],
        a: torch.Tensor,
        b: torch.Tensor,
        Dc: torch.Tensor,
        log_V0: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Optimized internal forward pass logic.
        Expects pre-calculated parameters to avoid redundant caching/softplus overhead in loops.
        """
        # 1. Gradient-Safe Velocity
        V = F.relu(velocity) + self.EPSILON
        
        # 1.5 Stability Check (RK4 Limit) - Only run if dt is high to save overhead?
        # For safety, we keep it. Overhead of .max() is small compared to safety.
        with torch.no_grad():
            max_v = V.max()
            critical_dt = 2.0 * Dc / max_v
            dt_val = dt.max().item() if isinstance(dt, torch.Tensor) else dt
            if dt_val > critical_dt:
                warnings.warn(f"RK4 Instability Risk: dt={dt_val:.2e} > {critical_dt.item():.4e} "
                              f"(2*Dc/V_max). Simulation may explode.", 
                              RuntimeWarning)
        
        # 2. RK4 Integration Steps
        # We pass self.Dc explicitly to avoid self access in loop
        k1 = self._calc_derivative(state_theta, V, Dc)
        
        theta_k2 = state_theta + (k1 * dt / 2)
        k2 = self._calc_derivative(theta_k2, V, Dc)
        
        theta_k3 = state_theta + (k2 * dt / 2)
        k3 = self._calc_derivative(theta_k3, V, Dc)
        
        theta_k4 = state_theta + (k3 * dt)
        k4 = self._calc_derivative(theta_k4, V, Dc)
        
        next_theta = state_theta + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        # Gradient-Safe State Update
        next_theta = F.relu(next_theta) 
        
        # 3. Calculate Friction
        # Math Opt: log(V/V0) = log(V) - log(V0)
        # Avoids div inside log
        term1 = a * (torch.log(V) - log_V0)
        
        # term2 = b * log(theta * V0 / Dc) 
        #       = b * (log(theta) + log(V0) - log(Dc))
        # Note: We need theta+EPSILON for log safety
        theta_safe_log = torch.log(next_theta + self.EPSILON)
        # We compute log(Dc) locally. Could pass it in too, but this is okay.
        log_Dc = torch.log(Dc) 
        
        term2 = b * (theta_safe_log + log_V0 - log_Dc)
        
        friction = self.mu0 + term1 + term2
        
        # Friction Floor
        friction = F.relu(friction)
        
        return friction, next_theta

    def forward(
        self, 
        velocity: torch.Tensor, 
        state_theta: torch.Tensor, 
        dt: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Standard forward pass. 
        Calculates parameters on the fly (overhead OK for single steps).
        """
        # 0. Input Checks
        if velocity.shape != state_theta.shape:
             raise RuntimeError(f"Shape mismatch: velocity {velocity.shape} vs state {state_theta.shape}.")

        if isinstance(dt, torch.Tensor) and dt.ndim > 0:
            if dt.shape != velocity.shape:
                 raise RuntimeError(f"Shape mismatch: dt {dt.shape} must match velocity {velocity.shape}.")

        # Prepare parameters
        a = self.a
        b = self.b
        Dc = self.Dc
        log_V0 = torch.log(self.V0) # Cached buffer, but log needed
        
        return self._forward_impl(velocity, state_theta, dt, a, b, Dc, log_V0)

    def forward_trajectory(
        self, 
        velocities: torch.Tensor, 
        dt: float, 
        initial_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process a full time-series trajectory efficiently (Hoisted Parameters).
        """
        # Ensure batch dimension
        is_1d = velocities.ndim == 1
        if is_1d:
            velocities = velocities.unsqueeze(0) # [1, Time]
            
        batch_size, steps = velocities.shape
        
        # Initialize state
        # Hoist parameters ONCE for the whole loop
        a = self.a
        b = self.b
        Dc = self.Dc
        log_V0 = torch.log(self.V0)
        
        if initial_state is None:
            # Steady state initialization: theta = Dc / V_initial
            v_init = F.relu(velocities[:, 0]) + self.EPSILON
            current_theta = Dc / v_init
        else:
            current_theta = initial_state
            if current_theta.ndim == 0:
                current_theta = current_theta.expand(batch_size)
                
        friction_history = []
        state_history = []
        
        # Loop through time using OPTIMIZED impl
        for t in range(steps):
            v_step = velocities[:, t]
            
            # Call internal impl avoiding softplus overhead
            f_step, current_theta = self._forward_impl(v_step, current_theta, dt, a, b, Dc, log_V0)
            
            friction_history.append(f_step)
            state_history.append(current_theta)
            
        # Stack results
        frictions = torch.stack(friction_history, dim=1) # [Batch, Time]
        states = torch.stack(state_history, dim=1)       # [Batch, Time]
        
        if is_1d:
            frictions = frictions.squeeze(0)
            states = states.squeeze(0)
            
        return frictions, states
