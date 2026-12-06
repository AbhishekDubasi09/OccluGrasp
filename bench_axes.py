"""Iteration 1: extra stress axes on top of the clutter levels.

Axes (applied to the rendered image or to the estimate):
  brightness   scale the image brightness (0.3 = dark room, 1.3 = glare)
  noise        add gaussian pixel noise (sigma in 0..255 units)
  calibration  shift the estimate by a fixed error in mm (bad camera-to-robot link)

Run:  .venv/Scripts/python bench_axes.py [trials]
Writes: axes_results.csv, axes_plot.png
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bench import make_scene, settle_and_render, find_red_cube, SUCCESS_MM

LEVELS_USED = [0, 2]          # clean scene and a covered-target scene
AXES = {
    "brightness": [0.3, 0.5, 0.7, 1.0, 1.3],
    "noise": [0, 10, 20, 40, 60],
    "calibration_mm": [0, 3, 6, 10, 15],
}


def perturb(rgb, axis, value, rng):
    if axis == "brightness":
        return np.clip(rgb.astype(float) * value, 0, 255).astype(np.uint8)
    if axis == "noise":
        out = rgb.astype(float) + rng.normal(0, value, rgb.shape)
        return np.clip(out, 0, 255).astype(np.uint8)
    return rgb


def run(trials):
    rows = []
    for level in LEVELS_USED:
        for t in range(trials):
            rng = np.random.default_rng(1000 * level + t)   # same seeds as bench.py
            cubes, _ = make_scene(level, rng)
            rgb, _, truth = settle_and_render(cubes)
            for axis, values in AXES.items():
                for v in values:
                    nrng = np.random.default_rng(7 * t + 1)
                    est = find_red_cube(perturb(rgb, axis, v, nrng))
                    if est is not None and axis == "calibration_mm":
                        est = est + np.array([v / 1000.0, 0.0])   # shift along x
                    err = np.nan if est is None else 1000 * np.linalg.norm(est - truth)
                    rows.append(dict(level=level, trial=t, axis=axis, value=v,
                                     detected=est is not None,
                                     success=bool(est is not None and err < SUCCESS_MM)))
        print(f"level {level} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("axes_results.csv", index=False)
    summ = df.groupby(["axis", "level", "value"])["success"].mean().round(3)
    print(summ.to_string())
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, axis in zip(axs, AXES):
        for level in LEVELS_USED:
            s = summ.loc[axis].xs(level, level="level")
            ax.plot(s.index, s.values, marker="o", label=f"level {level}")
        ax.set_title(axis); ax.set_ylim(0, 1.05); ax.legend()
    axs[0].set_ylabel("success rate (error < 10 mm)")
    plt.tight_layout(); plt.savefig("axes_plot.png", dpi=120)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
