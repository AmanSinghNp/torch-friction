"""
Simulate repeating earthquakes on a fault: a block pulled by a spring.

    python examples/earthquake_cycle.py
    python examples/earthquake_cycle.py --plot cycle.png   # needs matplotlib
"""
import argparse

import torch

from torch_friction import FrictionLayer, SpringSlider

YEAR = 365.25 * 86400


def plot(result, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, blue = "#0b0b0b", "#898781", "#2a78d6"
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), dpi=160, sharex=True, facecolor="#fcfcfb")
    years = result.time / YEAR
    series = (
        (result.stress / 1e6, "Stress on the fault (MPa)"),
        (result.velocity, "Slip velocity (m/s, log scale)"),
    )
    for ax, (values, label) in zip(axes, series):
        ax.plot(years, values, color=blue, lw=2)
        ax.set_title(label, loc="left", color=ink, fontsize=10)
        ax.set_facecolor("#fcfcfb")
        ax.tick_params(colors=muted, length=0)
        ax.grid(color="#e1e0d9", lw=0.6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Years", color=muted)
    fig.tight_layout()
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", type=float, default=150)
    parser.add_argument("--law", choices=("aging", "slip"), default="aging")
    parser.add_argument("--plot", help="write a figure to this file")
    args = parser.parse_args()

    # b > a: the fault weakens as it speeds up, so it can slip suddenly
    fault = FrictionLayer(a=0.010, b=0.015, Dc=0.01, law=args.law)
    model = SpringSlider(fault, stiffness=7.5e6, normal_stress=50e6, plate_velocity=1e-9)
    print(f"Spring stiffness {model.stiffness / 1e6:.1f} MPa/m, unstable below {model.critical_stiffness.item() / 1e6:.1f} MPa/m")

    with torch.no_grad():
        result = model(args.years * YEAR)

    print(f"{len(result.time)} solver steps\n")
    print("   year   slip (m)   stress drop (MPa)   peak velocity (m/s)")
    for event in result.events():
        print(f"{event.start / YEAR:7.1f}   {event.slip:8.2f}   {event.stress_drop / 1e6:17.1f}   {event.peak_velocity:19.2f}")
    if args.plot:
        plot(result, args.plot)


if __name__ == "__main__":
    main()
