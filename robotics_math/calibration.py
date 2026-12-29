"""Monotone calibration of a voltage-output force sensor."""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, lsq_linear


def measurements(path):
    """Load paired voltage and mass values, returning volts and newtons."""
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if rows.shape[1] != 2 or len(rows) < 8 or not np.isfinite(rows).all():
        raise ValueError("Expected at least eight finite voltage/mass pairs.")
    x, kg = rows.T
    if np.any(np.diff(x) <= 0) or np.any(kg < 0):
        raise ValueError("Voltages must increase and masses must be non-negative.")
    return x, 9.81 * kg


def screen(x, y):
    """Screen jumps using residuals from a robust quadratic pilot fit."""
    z = (x - x.mean()) / np.ptp(x)
    design = np.column_stack((np.ones_like(z), z, z**2))
    start = np.linalg.lstsq(design, y, rcond=None)[0]
    scale = max(float(np.median(np.abs(np.diff(y)))), 1e-9)
    fit = least_squares(lambda c: design @ c - y, start,
                        loss="soft_l1", f_scale=scale)
    if not fit.success:
        raise RuntimeError(fit.message)
    residual = y - design @ fit.x
    distance = np.abs(residual - np.median(residual))
    cutoff = max(3.5 * 1.4826 * np.median(distance), 1e-8)
    return distance <= cutoff


def monotone_table(x, y, penalty=1.0):
    """Fit nonnegative increments, then interpolate without overshoot."""
    if penalty < 0:
        raise ValueError("Smoothing penalty must be non-negative.")
    n = len(x)
    step = np.diff(x)
    cumulative = np.tril(np.ones((n, n)))
    slope = np.diff(np.eye(n), axis=0) * np.median(step) / step[:, None]
    # Penalize slope changes, accounting for gaps after outlier removal.
    change = np.diff(slope, axis=0) @ cumulative
    design = np.vstack([cumulative, np.sqrt(penalty) * change])
    target = np.r_[y, np.zeros(n - 2)]
    fit = lsq_linear(design, target, bounds=(0, np.inf), method="bvls")
    if not fit.success:
        raise RuntimeError(fit.message)
    return PchipInterpolator(x, cumulative @ fit.x, extrapolate=False)


def fit_models(x, y):
    poly = np.polynomial.Polynomial.fit
    return {
        "Linear": poly(x, y, 1).convert(),
        "Quadratic": poly(x, y, 2).convert(),
        "Monotone": monotone_table(x, y),
    }


def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors))))


@dataclass
class Calibration:
    volts: np.ndarray
    newtons: np.ndarray
    keep: np.ndarray
    models: dict
    metrics: dict

    def force(self, voltage, strict=False):
        """Convert scalar or array input to N. Warn and clamp, or reject."""
        x = np.asarray(voltage, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Voltage must be finite.")
        low, high = self.volts[self.keep][[0, -1]]
        if np.any((x < low) | (x > high)):
            if strict:
                raise ValueError("Voltage outside the calibration range.")
            warnings.warn("Voltage clipped to calibration endpoints.", stacklevel=2)
        result = self.models["Monotone"](np.clip(x, low, high))
        return result.item() if result.ndim == 0 else result


def calibrate(path):
    """Compare in-sample and conditional leave-one-out errors on the same pairs."""
    x, y = measurements(path)
    keep = screen(x, y)
    if keep.sum() < 5:
        raise ValueError("Too few inliers for the calibration check.")
    fitted = fit_models(x[keep], y[keep])
    held_errors = {name: [] for name in fitted}
    # Only hold out interior inliers. Every fold refits the screening model.
    for i in np.flatnonzero(keep)[1:-1]:
        left = np.arange(len(x)) != i
        train = np.flatnonzero(left)[screen(x[left], y[left])]
        if len(train) < 3 or not x[train[0]] < x[i] < x[train[-1]]:
            raise ValueError("A fold would require extrapolation.")
        for name, model in fit_models(x[train], y[train]).items():
            held_errors[name].append(model(x[i]) - y[i])
    metrics = {}
    for name, model in fitted.items():
        err = model(x[keep]) - y[keep]
        metrics[name] = {
            "mae_N": float(np.abs(err).mean()),
            "rmse_N": rmse(err),
            "interior_cv_rmse_N": rmse(held_errors[name]),
        }
    return Calibration(x, y, keep, fitted, metrics)
