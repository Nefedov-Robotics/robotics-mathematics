"""Planar four-bar inverse dynamics. Complex numbers represent points in SI."""

import numpy as np

D = 0.045 - 0.050j
LEFT = np.array([-0.045, -0.0534, 0.00558 - 0.0132j])
RIGHT = np.array([0.045, -0.0110, 0.083 - 0.0133j])
MASS = np.array([0.109, 0.166, 0.3056])
INERTIA = np.array([0.000149, 0.000256, 0.00139])
A, B, C = abs(RIGHT - LEFT)
GRAVITY, ALPHA = 9.81, 0.2


def sectors(a=A, b=B, c=C, fixed=D):
    """Two assembly sectors for this limited-travel linkage, in radians."""
    d, psi = abs(fixed), np.angle(fixed)
    radius = np.array([abs(c - b), c + b])
    cos_delta = (a*a + d*d - radius**2) / (2*a*d)
    if not np.all(abs(cos_delta) < 1):
        raise ValueError("This configuration does not have two bounded sectors.")
    small, large = np.arccos(cos_delta)
    return np.array([[psi + small, psi + large], [psi - large, psi - small]])


Q0, Q1 = sectors()[0]
DURATION = np.sqrt(2 * (Q1 - Q0) / ALPHA)


def angle_at(time):
    return Q0 + ALPHA * time**2 / 2


def pose(q, branch=-1):
    """Find rotated pin vectors, joint-to-COM offsets and mass centers."""
    if branch not in (-1, 1) or not np.isfinite(q):
        raise ValueError("Expected a finite angle and a branch in {-1, +1}.")
    p = A * np.exp(1j * q)
    r = abs(p - D)
    if r < abs(C - B) - 1e-12 or r > B + C + 1e-12:
        raise ValueError("The pin circles do not intersect.")
    projection = (C*C + r*r - B*B) / (2*r)
    h = np.sqrt(max(0.0, C*C - projection**2))
    joint = D + (projection + branch * 1j * h) * (p - D) / r
    arms = np.array([p, joint - p, joint - D])
    offset = -(arms / (RIGHT - LEFT)) * LEFT
    centers = np.array([0j, p, D]) + offset
    return arms, offset, centers


def derivatives(q):
    """Differentiate the closed loop twice with respect to the input angle."""
    (u, v, w), offset, _ = pose(q)
    jac = np.array([[-v.imag, w.imag], [v.real, -w.real]])

    def solve(rhs, first):
        return np.r_[first, np.linalg.solve(jac, [rhs.real, rhs.imag])]

    dp = solve(-1j * u, 1.0)
    ddp = solve(u + v * dp[1]**2 - w * dp[2]**2, 0.0)
    dc = 1j * offset * dp
    ddc = offset * (1j * ddp - dp**2)
    dc[1] += 1j * u
    ddc[1] -= u
    return dc, ddc, dp, ddp


def torque(q):
    """Input torque in N m, positive counterclockwise. Excludes both toggles."""
    if not Q0 < q < Q1:
        raise ValueError("Use an angle strictly inside the selected sector.")
    dc, ddc, dp, ddp = derivatives(q)
    inertia = MASS @ (abs(dc)**2) + INERTIA @ (dp**2)
    half_derivative = MASS @ (dc.conj() * ddc).real + INERTIA @ (dp * ddp)
    potential_slope = GRAVITY * (MASS @ dc.imag)
    return inertia * ALPHA + half_derivative * 2 * ALPHA * (q - Q0) + potential_slope


def newton_euler(time, dt=1e-4):
    """Recover torque and pin reactions via independent time differences."""
    if not (dt > 0 and dt < time < DURATION - dt):
        raise ValueError("The difference stencil must stay inside the stroke.")
    arms, _, centers = pose(angle_at(time))
    prev, _, before = pose(angle_at(time - dt))
    nxt, _, after = pose(angle_at(time + dt))
    acc = (after - 2 * centers + before) / dt**2
    angular = (np.angle(nxt / arms) + np.angle(prev / arms)) / dt**2
    joints = [0j, arms[0], D + arms[2], D]
    mat, rhs = np.zeros((9, 9)), np.zeros(9)
    for j in range(3):
        i = 3 * j
        load = MASS[j] * (acc[j] + 1j * GRAVITY)
        rhs[i:i+3] = [load.real, load.imag, INERTIA[j] * angular[j]]
        # Adjacent bodies receive opposite reactions at a shared pin.
        for pin, sign in [(j, 1 if j == 0 else -1), (j + 1, 1)]:
            arm = joints[pin] - centers[j]
            k = 2 * pin
            mat[i, k] = mat[i+1, k+1] = sign
            mat[i+2, k:k+2] = sign * np.array([-arm.imag, arm.real])
    mat[2, 8] = 1
    return np.linalg.solve(mat, rhs)[-1]


def compare():
    """Check the two inverse dynamics calculations away from singularities."""
    times = DURATION * np.array([0.10, 0.25, 0.45, 0.60, 0.75, 0.90, 0.98])
    exact = np.array([torque(angle_at(t)) for t in times])
    numerical = np.array([newton_euler(t) for t in times])
    return times, exact, numerical
