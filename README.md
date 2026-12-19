# OccluGrasp

A small, reproducible benchmark that measures how a plain geometric cube finder (colour mask, biggest blob, rotated rectangle) breaks as a tabletop scene gets more cluttered and the target cube gets covered.

Status: **simulation only**. The real-arm (Franka) comparison is not done yet.

## What it does

- Builds a MuJoCo table with one red target cube and up to 20 distractor cubes.
- Drops some cubes on top of the target to cover it, and adds orange decoys that look similar to red.
- Renders a top-down camera image and runs the finder (OpenCV).
- Compares the estimated cube position with the true position from the simulator.
- A trial counts as a success if the error is under 10 mm.

Six clutter levels, 100 trials each, fixed random seeds, so every run gives the same numbers.

| Level | Extra cubes | Dropped on target | Orange decoys |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1 | 3 | 0 | 0 |
| 2 | 6 | 1 | 0 |
| 3 | 10 | 1 | 0 |
| 4 | 15 | 2 | 1 |
| 5 | 20 | 3 | 2 |

## Result (simulation)

| Level | Success rate | Detected | Median error (mm) | Median visible pixels |
|---|---|---|---|---|
| 0 | 1.00 | 1.00 | 0.77 | 1828 |
| 1 | 1.00 | 1.00 | 0.77 | 1860 |
| 2 | 0.33 | 0.84 | 15.2 | 384 |
| 3 | 0.34 | 0.88 | 15.4 | 396 |
| 4 | 0.19 | 0.66 | 15.1 | 229 |
| 5 | 0.18 | 0.61 | 15.2 | 212 |

Why it fails: when the target is mostly covered, the visible red blob is only a part of the cube, so its centre is about 15 mm away from the true centre.

![plot](plot.png)

## Iteration 1: lighting, noise, calibration error (simulation)

`bench_axes.py` applies one stress at a time to the same scenes (50 trials each). Level 0 is a clean scene, level 2 has a covered target. Success rate:

| Stress | Value | Level 0 | Level 2 |
|---|---|---|---|
| Brightness | 0.3 | 0.00 | 0.00 |
| Brightness | 0.5 | 1.00 | 0.28 |
| Brightness | 1.0 (normal) | 1.00 | 0.28 |
| Brightness | 1.3 | 0.50 | 0.06 |
| Pixel noise (sigma) | 10 | 1.00 | 0.22 |
| Pixel noise (sigma) | 20 | 0.36 | 0.00 |
| Pixel noise (sigma) | 40 | 0.00 | 0.00 |
| Calibration shift | 10 mm | 1.00 | 0.30 |
| Calibration shift | 15 mm | 0.00 | 0.10 |

What it shows:
- The finder is fragile to dark and bright images and to pixel noise above sigma 10, because the fixed colour thresholds stop matching the cube.
- Calibration error matters less than it looks here. At 10 mm the clean scene still passes only because the finder has a small bias (about 0.5 mm toward -x) that cancels part of the shift, so 10 mm sits right at the 10 mm success limit.
- Level 2 at normal settings gives 0.28 with 50 trials, 0.33 with the 100 trials in the main table. Treat differences of a few points as noise.

![axes](axes_plot.png)

## Run it

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt
.venv/Scripts/python bench.py          # writes results.csv, summary.csv, plot.png
.venv/Scripts/python demo.py 0 2 5     # live view and demo.mp4
.venv/Scripts/pip install pytest
.venv/Scripts/python -m pytest tests   # finder and scene checks, no rendering
```

## Files

- `bench.py`: scene builder, finder and benchmark loop
- `bench_axes.py`: brightness, noise and calibration stress tests, writes `axes_results.csv` and `axes_plot.png`
- `demo.py`: live MuJoCo and camera windows, records `demo.mp4`
- `results.csv`, `summary.csv`, `plot.png`: outputs
- `sample_level*.png`, `demo_level*.png`: example images per level

## Planned

- Fix the fragile colour thresholds (adaptive thresholds) and re-test.
- Hidden-centre fix using depth.
- Same scenes on a real Franka arm, to measure the sim-to-real gap.
- C++ port of the finder and runner, with a speed comparison against Python.
- Related work section, written after reading the full papers.

## Limits

- One simple finder, one camera view, 4 cm cubes.
- Success is measured as position error only, not as an actual grasp.
