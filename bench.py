"""Clutter benchmark: how well does a geometric (colour + shape) finder
locate a red target cube as the pile around it gets messier?

Run:  .venv/Scripts/python bench.py [trials_per_level]
Writes: results.csv, summary.csv, plot.png, sample_level*.png
"""
import sys
import numpy as np
import cv2
import mujoco
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W, H = 640, 480
CAM_Z = 0.6            # camera height above table (m)
FOVY = 45.0            # vertical field of view (deg)
HALF = 0.02            # cube half-size (m): 4 cm cubes
SUCCESS_MM = 10.0      # a grasp works if the estimate is within 10 mm
MIN_AREA_PX = 30       # smaller red blobs are ignored

# level: (extra cubes, cubes dropped ON the target, orange decoys)
LEVELS = {0: (0, 0, 0), 1: (3, 0, 0), 2: (6, 1, 0),
          3: (10, 1, 0), 4: (15, 2, 1), 5: (20, 3, 2)}
COLOURS = {"red": (0.85, 0.05, 0.05), "orange": (0.95, 0.45, 0.05),
           "green": (0.1, 0.7, 0.1), "blue": (0.1, 0.2, 0.85),
           "yellow": (0.95, 0.85, 0.1)}


def build_model(cubes):
    """cubes: list of (name, colour, x, y, z, yaw)."""
    bodies = ""
    for name, col, x, y, z, yaw in cubes:
        r, g, b = COLOURS[col]
        bodies += (f'<body name="{name}" pos="{x} {y} {z}" euler="0 0 {yaw}">'
                   f'<freejoint/><geom name="{name}" type="box" '
                   f'size="{HALF} {HALF} {HALF}" rgba="{r} {g} {b} 1" '
                   f'friction="1 0.01 0.001"/></body>')
    xml = f"""<mujoco><option timestep="0.002"/>
    <visual><global offwidth="{W}" offheight="{H}"/></visual>
    <worldbody>
      <light pos="0 0 1" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
      <geom name="table" type="plane" size="0.5 0.5 0.1" rgba="0.8 0.8 0.8 1"/>
      <camera name="top" pos="0 0 {CAM_Z}" xyaxes="1 0 0 0 1 0" fovy="{FOVY}"/>
      {bodies}
    </worldbody></mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def make_scene(level, rng):
    n_extra, n_on_target, n_orange = LEVELS[level]
    tx, ty = rng.uniform(-0.08, 0.08, 2)
    cubes = [("target", "red", tx, ty, HALF + 0.001, rng.uniform(0, 3.14))]
    for i in range(n_extra):
        col = rng.choice(["green", "blue", "yellow"])
        # keep neighbours near the target so they actually crowd it
        for _ in range(50):
            x, y = tx + rng.uniform(-0.12, 0.12), ty + rng.uniform(-0.12, 0.12)
            if np.hypot(x - tx, y - ty) > 2.2 * HALF:   # not inside the target
                break
        # staggered drop heights so neighbours pile up instead of overlapping
        cubes.append((f"d{i}", col, x, y, HALF + 0.001 + 0.045 * (i % 4),
                      rng.uniform(0, 3.14)))
    # spread dropped cubes in height so they fall one after another
    for i in range(n_on_target):
        cubes.append((f"occ{i}", rng.choice(["green", "blue", "yellow"]),
                      tx + rng.uniform(-0.012, 0.012),
                      ty + rng.uniform(-0.012, 0.012),
                      0.1 + 0.07 * i, rng.uniform(0, 3.14)))
    for i in range(n_orange):
        x, y = tx + rng.uniform(-0.1, 0.1), ty + rng.uniform(-0.1, 0.1)
        cubes.append((f"orange{i}", "orange", x, y, 0.3 + 0.07 * i,
                      rng.uniform(0, 3.14)))
    return cubes, (tx, ty)


def settle_and_render(cubes):
    model = build_model(cubes)
    data = mujoco.MjData(model)
    # push overlapping starting cubes apart by letting physics resolve them
    for _ in range(1500):
        mujoco.mj_step(model, data)
    r = mujoco.Renderer(model, H, W)
    r.update_scene(data, camera="top")
    rgb = r.render().copy()
    r.enable_segmentation_rendering()
    r.update_scene(data, camera="top")
    seg = r.render()[..., 0].copy()
    r.close()
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target")
    tpos = data.body("target").xpos[:2].copy()
    return rgb, int((seg == gid).sum()), tpos


def find_red_cube(rgb):
    """Geometric finder: red mask -> biggest blob -> rotated rectangle."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 120, 80), (6, 255, 255)) | \
        cv2.inRange(hsv, (174, 120, 80), (179, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) >= MIN_AREA_PX]
    if not cnts:
        return None
    (u, v), _, _ = cv2.minAreaRect(max(cnts, key=cv2.contourArea))
    f = (H / 2) / np.tan(np.radians(FOVY) / 2)
    depth = CAM_Z - 2 * HALF            # distance to the top face of a cube
    return np.array([(u - W / 2) / f * depth, -(v - H / 2) / f * depth])


def run(trials):
    rows = []
    for level in LEVELS:
        for t in range(trials):
            rng = np.random.default_rng(1000 * level + t)   # same seeds every run
            cubes, _ = make_scene(level, rng)
            rgb, vis_px, truth = settle_and_render(cubes)
            est = find_red_cube(rgb)
            err = np.nan if est is None else 1000 * np.linalg.norm(est - truth)
            rows.append(dict(level=level, trial=t, visible_px=vis_px,
                             detected=est is not None, error_mm=err,
                             success=bool(est is not None and err < SUCCESS_MM)))
            if t == 0:
                cv2.imwrite(f"sample_level{level}.png",
                            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        print(f"level {level} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv("results.csv", index=False)
    summ = df.groupby("level").agg(
        success_rate=("success", "mean"), detected_rate=("detected", "mean"),
        median_error_mm=("error_mm", "median"),
        median_visible_px=("visible_px", "median")).round(3)
    summ.to_csv("summary.csv")
    print(summ)
    ax = summ["success_rate"].plot(marker="o", ylim=(0, 1.05))
    ax.set_xlabel("clutter level"); ax.set_ylabel("success rate (error < 10 mm)")
    ax.set_title("Geometric cube finder vs clutter (simulation)")
    plt.tight_layout(); plt.savefig("plot.png", dpi=120)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
