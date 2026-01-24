import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional, Union

class RateStateLayer(nn.Module):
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
        
        self.mu0 = nn.Parameter(torch.tensor(mu0))
        
        # We use internal unconstrained parameters and apply softplus to enforce positivity
        def inv_softplus(x):
            return math.log(math.exp(x) - 1.0)
            
        self._a = nn.Parameter(torch.tensor(inv_softplus(a)))
        self._b = nn.Parameter(torch.tensor(inv_softplus(b)))
        self._Dc = nn.Parameter(torch.tensor(inv_softplus(Dc)))
        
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

    def forward(
        self, 
        velocity: torch.Tensor, 
        state_theta: torch.Tensor, 
        dt: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with RK4 Integration for stability.
        
        Args:
            velocity (Tensor): The slip rate V (m/s).
            state_theta (Tensor): The previous state variable theta (s).
            dt (float): The time step size (s).
            
        Returns:
            friction (Tensor): Calculated friction coefficient.
            next_theta (Tensor): Updated state variable.
        """
        # Get positive physical parameters
        a = self.a
        b = self.b
        Dc = self.Dc

        # 1. Safety Clamp
        V = torch.clamp(velocity, min=1e-12)
        
        # 2. Define the Differential Equation (d_theta / dt)
        def get_derivative(theta_val, v_val):
            # Safe clamping for internal log calculations
            theta_val = torch.clamp(theta_val, min=1e-12)
            
            if self.law == 'aging':
                # Dieterich Law: d_theta/dt = 1 - (V * theta / Dc)
                return 1.0 - (v_val * theta_val / Dc)
            elif self.law == 'slip':
                # Ruina Slip Law: d_theta/dt = - (V * theta / Dc) * ln(V * theta / Dc)
                # Note: This law evolves ONLY when V > 0.
                term = (v_val * theta_val / Dc)
                # prevent log(0) or negative
                term = torch.clamp(term, min=1e-12) 
                return -1.0 * term * torch.log(term)
            else:
                return 0.0

        # 3. RK4 Integration Steps
        # k1: Slope at the beginning
        k1 = get_derivative(state_theta, V)
        
        # k2: Slope at the midpoint (using k1)
        theta_k2 = state_theta + (k1 * dt / 2)
        k2 = get_derivative(theta_k2, V)
        
        # k3: Slope at the midpoint (using k2)
        theta_k3 = state_theta + (k2 * dt / 2)
        k3 = get_derivative(theta_k3, V)
        
        # k4: Slope at the end
        theta_k4 = state_theta + (k3 * dt)
        k4 = get_derivative(theta_k4, V)
        
        # Combine weighted average of slopes
        next_theta = state_theta + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        # Safety Clamp (Crucial for log stability)
        next_theta = torch.clamp(next_theta, min=1e-12)
        
        # 4. Calculate Friction (Constitutive Law) - Same for both laws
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
        
        Args:
            velocities (Tensor): Shape [Batch, Time] or [Time].
            dt (float): Time step in seconds.
            initial_state (Tensor, optional): Initial theta state. Defaults to steady state.
            
        Returns:
            frictions (Tensor): History of friction, same shape as velocities.
            states (Tensor): History of state theta, same shape as velocities.
        """
        # Ensure batch dimension
        is_1d = velocities.ndim == 1
        if is_1d:
            velocities = velocities.unsqueeze(0) # [1, Time]
            
        batch_size, steps = velocities.shape
        
        # Initialize state
        if initial_state is None:
            # Steady state initialization: theta = Dc / V_initial
            # We use the first velocity point. Clamp to avoid division by zero.
            v_init = torch.clamp(velocities[:, 0], min=1e-12)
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
