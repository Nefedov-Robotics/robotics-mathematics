"""Figures for the three numerical experiments."""

import matplotlib.pyplot as plt
import numpy as np

from . import linkage as link
from . import motion

NAVY = "#152f49"
BLUE = "#2557ac"
TEAL = "#007b70"
ORANGE = "#ba470e"
GRID = "#dee8ed"


def _style(axes):
    for ax in np.ravel(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#97acbc")
        ax.set_axisbelow(True)
        ax.grid(color=GRID, lw=0.8)
        ax.tick_params(colors=NAVY, labelsize=9)
        ax.title.set_color(NAVY)


def calibration_figure(sensor):
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.6, 6.0), sharex=True,
                                 height_ratios=[1.65, 1], layout="constrained")
    _style([ax, bx])
    x, y, keep = sensor.volts, sensor.newtons, sensor.keep
    grid = np.linspace(x[keep].min(), x[keep].max(), 500)
    ax.scatter(x[keep], y[keep], s=23, color=NAVY, label="Retained")
    ax.scatter(x[~keep], y[~keep], s=55, color=ORANGE, marker="x", label="Flagged")
    for name, color, style in [("Linear", ORANGE, "--"), ("Quadratic", BLUE, ":"),
                               ("Monotone", TEAL, "-")]:
        model = sensor.models[name]
        ax.plot(grid, model(grid), style, color=color, label=name, lw=2)
        bx.plot(x[keep], model(x[keep]) - y[keep], style, color=color, marker=".",
                lw=1.5, markersize=5)
    ax.set(title="Force calibration", ylabel="Reference force (N)")
    ax.legend(ncol=2, frameon=False, fontsize=9, loc="upper right")
    bx.axhline(0, color=NAVY, lw=0.8)
    bx.set(title="Residuals on retained samples", xlabel="Sensor voltage (V)",
           ylabel="Estimate − reference (N)")
    return fig


def motion_figure(profile):
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.0), layout="constrained")
    _style(axes)
    ay, av, at, an = axes.flat
    t = profile.time
    ay.plot(t, profile.y, color=BLUE, lw=2.1)
    av.plot(t, profile.speed, color=TEAL, lw=2.1)
    at.stairs(profile.tangential, t, baseline=None, color=BLUE, lw=1.8)
    an.plot(t, profile.normal, color=TEAL, lw=2.1)
    ay.set(title="Vertical position", ylabel="y (m)")
    av.set(title="Speed", ylabel="v (m/s)", ylim=(-0.2, 3.35))
    at.set(title="Tangential acceleration", ylabel="aₜ (m/s²)", ylim=(-2.4, 2.4))
    an.set(title="Normal acceleration", ylabel="aₙ (m/s²)", ylim=(-0.2, 3.35))
    for ax, cap in [(av, motion.V_MAX), (at, motion.AT_MAX),
                    (at, -motion.AT_MAX), (an, motion.AN_MAX)]:
        ax.axhline(cap, color=ORANGE, ls="--", lw=1.3)
    for ax in axes.flat:
        ax.set(xlim=(0, t[-1]), xlabel="Time (s)")
    return fig


def linkage_figure():
    fig = plt.figure(figsize=(10.0, 4.5), layout="constrained")
    polar = fig.add_subplot(121, projection="polar")
    ax = fig.add_subplot(122)
    polar.set_ylim(0, 1)
    polar.set_yticks([])
    polar.grid(False)
    polar.bar(0, 0.45, width=2*np.pi, bottom=0.5, color="#f0cabb")
    for j, (start, stop) in enumerate(link.sectors()):
        polar.bar(start, 0.45, width=stop-start, bottom=0.5, align="edge",
                  color=TEAL if j == 0 else "#65b6ab")
        polar.text((start+stop)/2, 0.72, str(j+1), color="white", weight="bold",
                   ha="center", va="center", size=14)
    polar.text(0, 0, f"{np.degrees(link.Q1-link.Q0):.2f}°\nper sector",
               ha="center", va="center", weight="bold", color=NAVY)
    polar.set_title("Reachable sectors in green", pad=18, color=NAVY)
    _style([ax])
    arms, _, centers = link.pose(0)
    p, q = arms[0], link.D + arms[2]
    for j, (left, right, color) in enumerate([(0j, p, BLUE), (p, q, ORANGE),
                                               (link.D, q, TEAL)]):
        z = 1000 * np.array([left, right])
        ax.plot(z.real, z.imag, "o-", color=color, lw=4, label=f"Link {j+1}")
    ax.scatter(centers.real*1000, centers.imag*1000, marker="x", s=50,
               color=NAVY, zorder=5, label="Mass centers")
    for z, name in [(0j, "O"), (p, "P"), (q, "Q"), (link.D, "D")]:
        ax.annotate(name, (z.real*1000, z.imag*1000), xytext=(5, 6),
                    textcoords="offset points")
    ax.set(xlim=(-10, 144), ylim=(-70, 37), xlabel="x (mm)", ylabel="y (mm)",
           title="Selected assembly at 0°", aspect="equal")
    ax.legend(ncol=2, loc="upper right", fontsize=8, frameon=False,
              handlelength=1.3, columnspacing=1.1)
    return fig


def torque_figure():
    part = 1 / (1 + np.exp(-np.linspace(-10, 10, 2001)))
    angles = link.Q0 + (link.Q1-link.Q0)*part
    times = np.sqrt(2*(angles-link.Q0)/link.ALPHA)
    tau = np.array([link.torque(q) for q in angles])
    checks, _, balance = link.compare()
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.5, 6.3), layout="constrained")
    _style([ax, bx])
    ax.plot(times, tau, color=BLUE, lw=2)
    ax.set_yscale("symlog", linthresh=0.2)
    ax.axvline(link.DURATION, color=ORANGE, ls="--", lw=1.2)
    ax.set(title="Open stroke · symmetric log scale", xlim=(-0.04, link.DURATION+0.06))
    bx.plot(times, tau, color=BLUE, label="Lagrange", lw=2)
    bx.scatter(checks, balance, color=TEAL, label="Newton–Euler", s=48, zorder=3)
    bx.set(xlim=(0.8, 3.63), ylim=(-0.095, 0.16), title="Interior of the stroke")
    bx.legend(loc="lower right", frameon=False, fontsize=9)
    for axis in (ax, bx):
        axis.set(xlabel="Time (s)", ylabel="Torque (N·m)")
        axis.axhline(0, color=NAVY, lw=0.8)
    return fig
