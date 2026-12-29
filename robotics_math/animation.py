"""A time-synchronized input torque trace and four-bar animation."""

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from . import linkage as link


def render(path, count=64):
    """Render a finite interior window. Never evaluate a toggle as a finite load."""
    bg, fg, muted = "#0b2035", "#f3f7fc", "#abc1d3"
    sea, gold, blue = "#4ed6bf", "#ffb069", "#78aaff"
    fig = plt.figure(figsize=(11.4, 5.0), dpi=100, facecolor=bg)
    arm = fig.add_axes([0.043, 0.14, 0.41, 0.62], facecolor=bg)
    chart = fig.add_axes([0.55, 0.225, 0.413, 0.46], facecolor=bg)
    fig.text(0.042, 0.906, "ROBOTICS MATHEMATICS     /     INVERSE DYNAMICS",
             color=sea, size=10, weight="bold")
    fig.text(0.042, 0.806, "Four-bar linkage", size=22, weight="bold", color=fg)
    fig.text(0.55, 0.806, "Input torque", size=22, weight="bold", color=fg)
    fig.text(0.55, 0.724, "N·m", color=muted, size=10)
    fig.text(0.962, 0.095, "Time (s)", size=10, color=muted, ha="right")
    fig.text(0.042, 0.056, "Interior window   /   0.80–3.63 s    ·    Constant input acceleration   0.20 rad/s²",
             size=10, color=muted)
    start, stop = 0.80, 3.63
    frames_t = np.linspace(start, stop, count)
    tgrid = np.linspace(start, stop, 300)
    torques = [link.torque(link.angle_at(t)) for t in tgrid]
    endpins = [link.D + link.pose(link.angle_at(t))[0][2] for t in tgrid]
    arm.set(xlim=(-0.018, 0.160), ylim=(-0.078, 0.094), aspect="equal")
    arm.axis("off")
    arm.plot(np.real(endpins), np.imag(endpins), ":", color=sea, lw=1.6, alpha=0.75)
    arm.plot([0, link.D.real], [0, link.D.imag], ls="--", color=muted, lw=1.4)
    arm.text(-0.013, 0.008, "O", color=fg, size=11)
    arm.text(link.D.real - 0.006, link.D.imag - 0.017, "D", color=fg, size=11)
    links = [arm.plot([], [], lw=9, solid_capstyle="round", color=color)[0]
             for color in (blue, gold, sea)]
    pins, = arm.plot([], [], "o", ms=9, color=bg, mec=fg, mew=1.7)
    arm_text = fig.text(0.043, 0.712, "", size=12, family="DejaVu Sans Mono", color=fg)
    readout = fig.text(0.96, 0.809, "", size=14, ha="right", color=gold,
                       family="DejaVu Sans Mono", weight="bold")
    chart.set(xlim=(0.76, 3.67), ylim=(-0.1, 0.16),
              yticks=[-0.1, -0.05, 0, 0.05, 0.1, 0.15])
    for spine in chart.spines.values():
        spine.set_visible(False)
    chart.tick_params(colors=muted, length=0, labelsize=10, pad=8)
    chart.grid(color="#284057", lw=0.9)
    chart.axhline(0, color="#577089", lw=1)
    chart.plot(tgrid, torques, color="#49627a", lw=2.3)
    elapsed, = chart.plot([], [], color=sea, lw=3.0)
    cursor = chart.axvline(start, lw=1.2, color=gold, ls="--")
    dot, = chart.plot([], [], "o", color=gold, ms=9, mec=bg, mew=1.4)
    frames = []
    for t in frames_t:
        q = link.angle_at(t)
        arms, _, _ = link.pose(q)
        p, joint = arms[0], link.D + arms[2]
        for line, (z1, z2) in zip(links, [(0j, p), (p, joint), (link.D, joint)]):
            line.set_data([z1.real, z2.real], [z1.imag, z2.imag])
        pts = np.array([0j, p, joint, link.D])
        pins.set_data(pts.real, pts.imag)
        tau = link.torque(q)
        arm_text.set_text(f"t {t:4.2f} s   /   q {np.degrees(q):+6.2f}°")
        readout.set_text(f"{tau:+.4f} N·m")
        cut = np.searchsorted(tgrid, t)
        elapsed.set_data(np.r_[tgrid[:cut], t], np.r_[torques[:cut], tau])
        cursor.set_xdata([t, t])
        dot.set_data([t], [tau])
        buf = BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        buf.seek(0)
        with Image.open(buf) as frame:
            frames.append(frame.convert("RGB").quantize(colors=128))
    plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0,
                   duration=[80]*(count-1)+[820], optimize=False, disposal=1)
