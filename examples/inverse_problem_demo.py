"""Recover rate-and-state friction parameters from a noisy velocity-step experiment."""
import torch

from torch_friction import FrictionLayer

NOISE = 1e-4
TRUE = {"a": 0.015, "b": 0.020, "Dc": 0.010}  # Dc in metres
START = {"a": 0.010, "b": 0.010, "Dc": 0.020}


def velocity_step(dt=50.0, before=20, after=140):
    """Slide at 1 micron/s, then at 10 microns/s, in m/s.

    b and Dc only show up while friction evolves to its new level, which takes several Dc of
    slip. This experiment slips 70 mm after the step, or 7 Dc.
    """
    return torch.cat([torch.full((before,), 1e-6), torch.full((after,), 1e-5)]).unsqueeze(0), dt


def simulate(layer, velocities, dt):
    """Friction for an experiment that starts at steady state."""
    return layer.forward_trajectory(velocities, dt)[0]


def fit(observed, velocities, dt, iterations=8, verbose=True):
    """Fit a, b and Dc by gradient-based optimization through the friction law."""
    layer = FrictionLayer(**START)
    # L-BFGS suits a handful of parameters that trade off against each other
    optimizer = torch.optim.LBFGS(layer.parameters(), lr=1.0, max_iter=5, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        # In units of the noise, so that a perfect fit has a loss near 1
        loss = ((simulate(layer, velocities, dt) - observed) / NOISE).pow(2).mean()
        loss.backward()
        return loss

    for i in range(iterations):
        loss = optimizer.step(closure)
        if verbose:
            print(f"Iteration {i:2d}: loss {loss.item():10.2f}")
    return layer


def main():
    torch.manual_seed(42)
    velocities, dt = velocity_step()
    with torch.no_grad():
        clean = simulate(FrictionLayer(**TRUE), velocities, dt)
        observed = clean + NOISE * torch.randn_like(clean)

    layer = fit(observed, velocities, dt)
    print(f"{'':4}{'start':>8}{'found':>8}{'true':>8}")
    for name, true in TRUE.items():
        print(f"{name:4}{START[name]:8.4f}{getattr(layer, name).item():8.4f}{true:8.4f}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Install matplotlib to save a plot of the fit.")
        return
    time = torch.arange(velocities.shape[1]) * dt / 60
    with torch.no_grad():
        fitted = simulate(layer, velocities, dt)[0]
        start = simulate(FrictionLayer(**START), velocities, dt)[0]
    plt.figure(figsize=(8, 4))
    plt.plot(time, observed[0], ".", ms=3, color="#898781", label="Noisy data")
    plt.plot(time, start, "--", color="#eb6834", label="Starting guess")
    plt.plot(time, fitted, color="#2a78d6", lw=2, label="Fit")
    plt.xlabel("Time (minutes)")
    plt.ylabel("Friction coefficient")
    plt.legend(frameon=False)
    plt.savefig("inverse_problem_result.png", dpi=150, bbox_inches="tight")
    print("Plot saved to inverse_problem_result.png")


if __name__ == "__main__":
    main()
