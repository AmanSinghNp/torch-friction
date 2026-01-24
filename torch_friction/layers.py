import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class RateStateLayer(nn.Module):
    def __init__(self, mu0=0.6, a=0.015, b=0.02, Dc=0.01, V0=1e-6):
        """
        Initializes the Rate-and-State Friction Layer.
        
        Args:
            mu0 (float): Reference friction coefficient.
            a (float): Direct effect parameter (empirical).
            b (float): Evolution effect parameter (empirical).
            Dc (float): Critical slip distance (meters).
            V0 (float): Reference velocity (m/s).
        """
        super().__init__()
        
        self.mu0 = nn.Parameter(torch.tensor(mu0))
        
        # We use internal unconstrained parameters and apply softplus to enforce positivity
        # Initialization: inv_softplus(y) = ln(exp(y) - 1)
        # We clamp inputs to log to avoid domain errors if user passes 0 (though default is >0)
        def inv_softplus(x):
            return math.log(math.exp(x) - 1.0)
            
        self._a = nn.Parameter(torch.tensor(inv_softplus(a)))
        self._b = nn.Parameter(torch.tensor(inv_softplus(b)))
        self._Dc = nn.Parameter(torch.tensor(inv_softplus(Dc)))
        
        # V0 is usually fixed, not learned
        self.register_buffer('V0', torch.tensor(V0))

    @property
    def a(self):
        return F.softplus(self._a)

    @property
    def b(self):
        return F.softplus(self._b)

    @property
    def Dc(self):
        return F.softplus(self._Dc)

    def forward(self, velocity, state_theta, dt):
        """
        Forward pass with RK4 Integration for stability.
        """
        # Get positive physical parameters
        a = self.a
        b = self.b
        Dc = self.Dc

        # 1. Safety Clamp
        V = torch.clamp(velocity, min=1e-12)
        
        # 2. Define the Differential Equation (d_theta / dt)
        # We make this a mini-function so RK4 can call it multiple times
        def get_derivative(theta_val, v_val):
            # Evolution Law: d_theta/dt = 1 - (V * theta / Dc)
            return 1.0 - (v_val * theta_val / Dc)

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
        
        # 4. Calculate Friction (Constitutive Law) - Same as before
        term1 = a * torch.log(V / self.V0)
        term2 = b * torch.log(next_theta * self.V0 / Dc)
        friction = self.mu0 + term1 + term2
        
        return friction, next_theta
