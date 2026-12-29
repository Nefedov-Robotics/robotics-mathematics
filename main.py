"""Run all experiments without a notebook server or a display."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from robotics_math import figures, linkage, motion
from robotics_math.calibration import calibrate


ROOT = Path(__file__).resolve().parent


def summarize(sensor, trip):
    times, lagrange, balance = linkage.compare()
    return {
        "calibration": {
            "samples": len(sensor.volts),
            "flagged_rows_1_based": (np.flatnonzero(~sensor.keep) + 1).tolist(),
            "conditional_cv_points": int(sensor.keep.sum() - 2),
            "metrics": sensor.metrics,
        },
        "motion": {
            "intervals": len(trip.tangential),
            "path_length_m": float(trip.s[-1]),
            "duration_s": float(trip.time[-1]),
            "lower_bound_s": float(trip.lower_time),
            "peak_speed_m_s": float(max(trip.speed)),
            "final_speed_m_s": float(trip.speed[-1]),
            "peak_abs_tangential_m_s2": float(max(abs(trip.tangential))),
            "normal_upper_bound_m_s2": float(trip.normal_bound),
        },
        "linkage": {
            "sectors_deg": np.degrees(linkage.sectors()).tolist(),
            "stroke_duration_s": float(linkage.DURATION),
            "torque_at_zero_angle_Nm": float(linkage.torque(0.0)),
            "comparison_times_s": times.tolist(),
            "max_torque_disagreement_Nm": float(max(abs(lagrange - balance))),
            "finite_peak_on_open_stroke": False,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("out"),
                        help="Directory for the JSON summary and plots")
    parser.add_argument("--animate", action="store_true", help="Also render the GIF")
    parser.add_argument("--intervals", type=int, default=16000, help="Path resolution")
    args = parser.parse_args()
    if args.intervals < 32:
        parser.error("--intervals must be at least 32")
    sensor = calibrate(ROOT / "data/calibration.csv")
    trip = motion.plan(args.intervals)
    summary = summarize(sensor, trip)
    folder = args.out
    folder.mkdir(parents=True, exist_ok=True)
    content = json.dumps(summary, indent=2, allow_nan=False)
    (folder / "summary.json").write_text(content + "\n", encoding="utf-8")
    for name, figure in [
        ("calibration", figures.calibration_figure(sensor)),
        ("motion", figures.motion_figure(trip)),
        ("linkage", figures.linkage_figure()),
        ("torque", figures.torque_figure()),
    ]:
        figure.savefig(folder / f"{name}.png", dpi=150)
        plt.close(figure)
    if args.animate:
        from robotics_math.animation import render
        render(folder / "four-bar.gif")
    print("Calibration      fit RMSE     interior CV RMSE")
    for name, row in sensor.metrics.items():
        print(f"{name:14} {row['rmse_N']:9.3f} N    {row['interior_cv_rmse_N']:9.3f} N")
    print(f"Motion          {trip.time[-1]:.6f} s, bound {trip.lower_time:.6f} s")
    print(f"Four-bar        {linkage.DURATION:.6f} s, no finite full-stroke peak")
    print(f"Results         {folder}")


if __name__ == "__main__":
    main()
