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
        
        self.mu0 = nn.Parameter(torch.as_tensor(mu0, dtype=torch.float32))
        
        # Helper to safely initialize softplus parameters from float or tensor inputs
        # Initialization: inv_softplus(y) = ln(exp(y) - 1)
        def robust_inv_softplus(x):
            if isinstance(x, torch.Tensor):
                x_val = x.item()
            else:
                x_val = float(x)
            
            # Avoid domain error if user passes <= 0
            if x_val <= 0:
                raise ValueError(f"Initial parameter must be positive for softplus, got {x_val}")
                
            # Use math.exp for scalar initialization (safe due to softplus domain)
            # For extremely large values, we could use a linear approximation, but friction params are small.
            return math.log(math.exp(x_val) - 1.0)
            
        self._a = nn.Parameter(torch.tensor(robust_inv_softplus(a)))
        self._b = nn.Parameter(torch.tensor(robust_inv_softplus(b)))
        self._Dc = nn.Parameter(torch.tensor(robust_inv_softplus(Dc)))
        
        # V0 is usually fixed, not learned
        self.register_buffer('V0', torch.tensor(V0))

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

    def forward(
        self, 
        velocity: torch.Tensor, 
        state_theta: torch.Tensor, 
        dt: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with RK4 Integration for stability.
        """
        # 0. Broadcasting Check
        if velocity.shape != state_theta.shape:
             raise RuntimeError(f"Shape mismatch: velocity {velocity.shape} vs state {state_theta.shape}. "
                                "They must match for element-wise physics evolution.")

        # Get positive physical parameters
        a = self.a
        b = self.b
        Dc = self.Dc

        # 1. Safety Clamp
        V = torch.clamp(velocity, min=self.EPSILON)
        
        # 1.5 Stability Check (RK4 Limit)
        # Critical time step constraint: dt < 2 * Dc / V
        # We check roughly against the max Velocity in this batch
        with torch.no_grad():
            max_v = V.max()
            critical_dt = 2.0 * Dc / max_v
            if dt > critical_dt:
                warnings.warn(f"RK4 Instability Risk: dt={dt} > {critical_dt.item():.4e} "
                              f"(2*Dc/V_max). Simulation may explode or produce NaNs.", 
                              RuntimeWarning)
        
        # 2. Define the Differential Equation (d_theta / dt)
        def get_derivative(theta_val, v_val):
            # Safe clamping for internal log calculations
            theta_val = torch.clamp(theta_val, min=self.EPSILON)
            
            if self.law == 'aging':
                # Dieterich Law: d_theta/dt = 1 - (V * theta / Dc)
                return 1.0 - (v_val * theta_val / Dc)
            elif self.law == 'slip':
                # Ruina Slip Law: d_theta/dt = - (V * theta / Dc) * ln(V * theta / Dc)
                term = (v_val * theta_val / Dc)
                term = torch.clamp(term, min=self.EPSILON) 
                return -1.0 * term * torch.log(term)
            else:
                return 0.0

        # 3. RK4 Integration Steps
        k1 = get_derivative(state_theta, V)
        
        theta_k2 = state_theta + (k1 * dt / 2)
        k2 = get_derivative(theta_k2, V)
        
        theta_k3 = state_theta + (k2 * dt / 2)
        k3 = get_derivative(theta_k3, V)
        
        theta_k4 = state_theta + (k3 * dt)
        k4 = get_derivative(theta_k4, V)
        
        next_theta = state_theta + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        # Safety Clamp (Crucial for log stability)
        next_theta = torch.clamp(next_theta, min=self.EPSILON)
        
        # 4. Calculate Friction
        term1 = a * torch.log(V / self.V0)
        term2 = b * torch.log(next_theta * self.V0 / Dc)
        friction = self.mu0 + term1 + term2
        
        return friction, next_theta

    def forward_trajectory(
        self, 
        velocities: torch.Tensor, 
        dt: float, 
        initial_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process a full time-series trajectory efficiently.
        """
        # Ensure batch dimension
        is_1d = velocities.ndim == 1
        if is_1d:
            velocities = velocities.unsqueeze(0) # [1, Time]
            
        batch_size, steps = velocities.shape
        
        # Initialize state
        if initial_state is None:
            # Steady state initialization: theta = Dc / V_initial
            v_init = torch.clamp(velocities[:, 0], min=self.EPSILON)
            current_theta = self.Dc / v_init
        else:
            current_theta = initial_state
            if current_theta.ndim == 0:
                current_theta = current_theta.expand(batch_size)
                
        friction_history = []
        state_history = []
        
        # Loop through time
        for t in range(steps):
            v_step = velocities[:, t]
            f_step, current_theta = self.forward(v_step, current_theta, dt)
            
            friction_history.append(f_step)
            state_history.append(current_theta)
            
        # Stack results
        frictions = torch.stack(friction_history, dim=1) # [Batch, Time]
        states = torch.stack(state_history, dim=1)       # [Batch, Time]
        
        if is_1d:
            frictions = frictions.squeeze(0)
            states = states.squeeze(0)
            
        return frictions, states
