# Robotics Mathematics

[По-русски](README.ru.md) · [Executable notebook](Robotics_Mathematics.ipynb) · [Numerical results](docs/summary.json) · [Tests](tests/)

Three experiments in sensor calibration, path timing and inverse dynamics. Each one pairs a numerical result with a way to check it.

![A four-bar mechanism moves through its stroke while the marker tracks its computed input torque](docs/four-bar.gif)

*The animation follows the selected assembly from 0.80 to 3.63 s. The two fixed pivots are O and D. The chart shows the input torque at the same instant. Playback is slowed down and restarts after the forward pass.*

## Results at a glance

| Engineering question | Result | Check |
|---|---|---|
| How accurately can voltage predict force? | 4.619 N fit RMSE for a monotone table | A quadratic predicts held-out voltages better |
| How fast can the vehicle finish at rest? | 5.330215 s over 9.803 m | The gap to a lower time bound is 0.341 ms |
| What torque does the four-bar need? | 0.131989 N·m at zero input angle | Two dynamics calculations agree within 3 × 10⁻⁸ N·m at seven times |

## Run the experiments

The [standalone notebook](Robotics_Mathematics.ipynb) includes the numerical inputs, equations, executable Python and saved plots. Download it individually for Jupyter or Google Colab. It needs NumPy, SciPy and Matplotlib.

For the command line, open the repository root and run the following on Linux or macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```

The default run writes four PNGs and a machine-readable summary to `out/`. To regenerate the animation as well, run `python main.py --animate`. To try a coarser grid, run `python main.py --intervals 1000 --out out/coarse`. The [reference outputs](docs/) remain unchanged.

Tested locally with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. Last digits can vary by platform.

## 01 · Force sensor calibration

[Source](robotics_math/calibration.py) · [Measurements](data/calibration.csv) · [Checks](tests/test_calibration.py)

Each observation pairs an output voltage with a known mass. A robust quadratic fit flags four unusual readings. All 40 observations remain in the CSV. Three models fit the remaining 36 points and predict 34 held-out interior values one at a time.

| Model | Fit RMSE, N | Held-out RMSE, N |
|---|---:|---:|
| Linear | 12.941 | 12.947 |
| Quadratic | 6.442 | **7.049** |
| Monotone table | **4.619** | 7.536 |

The table preserves the order of the readings. The quadratic uses three coefficients and had the lowest interpolation error. The holdout check is conditional on the initial outlier screen. An independent measurement series would be needed to test repeatability.

```python
from robotics_math.calibration import calibrate

sensor = calibrate("data/calibration.csv")
print(sensor.force([4, 7, 10], strict=True))  # volts in, newtons out
```

![Calibration curves, excluded observations and signed residuals](docs/calibration.png)

## 02 · Time-constrained motion

[Source](robotics_math/motion.py) · [Checks](tests/test_motion.py)

The vehicle follows $y=3x\ln(x/5)$ on $0<x\le4$ m, with $y(0)=0$ by continuity. It starts and ends at rest. The speed limit is 3 m/s. Tangential and normal acceleration are limited to 2 and 3 m/s² respectively.

Planning in squared speed makes the acceleration constraints simple. A forward pass limits acceleration and a backward pass reserves braking distance. The planner checks curvature extrema between grid points and handles the singular origin separately. A second calculation relaxes the curvature constraint between samples to bound the best possible time. The numerical bound assumes perfect path tracking and no jerk limit.

![Position, speed and acceleration traces with dashed limits](docs/motion.png)

## 03 · Four-bar inverse dynamics

[Source](robotics_math/linkage.py) · [Checks](tests/test_linkage.py) · [Animation code](robotics_math/animation.py)

Circle intersection gives two equal travel sectors. The selected sector runs from −28.299° to 50.210°. At a constant input acceleration of 0.2 rad/s² from rest, the input reaches the far toggle in **3.701688 s**. Starting at 0° would cover only part of the stroke.

![Reachable angles and selected linkage assembly with mass centers](docs/linkage.png)

The Lagrange calculation uses analytical derivatives of the loop closure. A separate Newton–Euler calculation estimates accelerations by finite differences and solves for eight reaction components plus drive torque.

**Why there is no finite full-stroke peak.** The drive reaches the final toggle at nonzero speed. The effective inertia diverges as the last two links become collinear. Halving the angular gap near the toggle roughly quadruples the torque. A motor sizing calculation would need a specified operating margin, a compatible motion law and external loads.

![Full open-stroke torque and an interior comparison of the two dynamics methods](docs/torque.png)

## Project notes

Portfolio project by Alexander Nefedov, based on the Skillbox Mathematics for Robotics course. The paired measurements and numerical parameters come from the course exercise. The implementation, diagrams and documentation were prepared with AI assistance. The notebook is a self-contained snapshot. The Python modules drive the command-line experiments and tests.
