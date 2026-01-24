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

    def forward(
        self, 
        velocity: torch.Tensor, 
        state_theta: torch.Tensor, 
        dt: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with RK4 Integration for stability.
        """
        # 0. Input Checks
        if velocity.shape != state_theta.shape:
             raise RuntimeError(f"Shape mismatch: velocity {velocity.shape} vs state {state_theta.shape}. "
                                "They must match for element-wise physics evolution.")

        # Ensure dt is scalar-likes handled correctly or matches batch
        if isinstance(dt, torch.Tensor) and dt.ndim > 0:
            if dt.shape != velocity.shape:
                 raise RuntimeError(f"Shape mismatch: dt {dt.shape} must match velocity {velocity.shape} or be scalar.")

        # Get positive physical parameters
        a = self.a
        b = self.b
        Dc = self.Dc

        # 1. Gradient-Safe Velocity
        # Use ReLU + Epsilon to preserve gradients for 0 < V < Epsilon
        V = F.relu(velocity) + self.EPSILON
        
        # 1.5 Stability Check (RK4 Limit)
        # Critical time step constraint: dt < 2 * Dc / V
        with torch.no_grad():
            max_v = V.max()
            critical_dt = 2.0 * Dc / max_v
            # Handle Tensor dt vs float dt for comparison
            dt_val = dt.max().item() if isinstance(dt, torch.Tensor) else dt
            if dt_val > critical_dt:
                warnings.warn(f"RK4 Instability Risk: dt={dt_val:.2e} > {critical_dt.item():.4e} "
                              f"(2*Dc/V_max). Simulation may explode or produce NaNs.", 
                              RuntimeWarning)
        
        # 2. Define the Differential Equation (d_theta / dt)
        def get_derivative(theta_val, v_val):
            # Gradient-Safe Clamp: 
            # We want theta to be positive. Use ReLU + Epsilon for derivative calc usage?
            # Ideally theta should physically stay positive. 
            # For derivative check, we ensure it doesn't blow up log terms if we used them.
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
        
        # Gradient-Safe State Update:
        # Don't hard clamp to EPSILON (kills grad). 
        # But we need positive state for next step's log.
        # We allow it to be 0 (via ReLU) and add EPSILON locally in log.
        # However, we must return next_theta for the recursion. 
        # If we return <0, the next step might fail.
        # Solution: Return ReLU(next_theta) to allow 0 but not negative.
        # This keeps gradients for >0. Dead zone <0 is acceptable as physical impossibility.
        next_theta = F.relu(next_theta) 
        
        # 4. Calculate Friction
        # Use Epsilon inside log to preserve gradients for V or theta near 0
        term1 = a * torch.log(V / self.V0)
        term2 = b * torch.log((next_theta + self.EPSILON) * self.V0 / Dc)
        friction = self.mu0 + term1 + term2
        
        # Friction Floor: Physics forbids negative friction
        friction = F.relu(friction)
        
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
            v_init = F.relu(velocities[:, 0]) + self.EPSILON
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
