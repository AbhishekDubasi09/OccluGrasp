"""Live demo: watch cubes drop, then watch the finder try to locate the red cube.

Run:  .venv/Scripts/python demo.py [level level ...]     (default: 0 2 5)
Opens: a MuJoCo window (the 3D table) and an OpenCV window (the robot camera).
Writes: demo.mp4 (left = 3D view, right = robot camera) and demo_level*.png
"""
import sys
import time
import numpy as np
import cv2
import mujoco
import mujoco.viewer
import bench
from bench import W, H, FOVY, CAM_Z, HALF, SUCCESS_MM

FPS = 30
STEPS_PER_FRAME = int(1 / FPS / 0.002)     # physics step is 2 ms
DROP_FRAMES = 3 * FPS                      # 3 s for the cubes to fall and settle
HOLD_FRAMES = 3 * FPS                      # 3 s showing the result


def to_pixel(xy):
    f = (H / 2) / np.tan(np.radians(FOVY) / 2)
    depth = CAM_Z - 2 * HALF
    return int(W / 2 + f * xy[0] / depth), int(H / 2 - f * xy[1] / depth)


def label(img, text, y, colour=(255, 255, 255)):
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(img, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)


def run_level(level, writer):
    rng = np.random.default_rng(1000 * level + 7)
    cubes, _ = bench.make_scene(level, rng)
    model = bench.build_model(cubes)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, H, W)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, 0.03]
    cam.distance, cam.elevation, cam.azimuth = 0.75, -40, 90
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target")
    result = None

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = cam.lookat
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 0.75, -40, 90
        for frame in range(DROP_FRAMES + HOLD_FRAMES):
            t0 = time.time()
            for _ in range(STEPS_PER_FRAME):
                mujoco.mj_step(model, data)
            renderer.update_scene(data, camera=cam)
            left = renderer.render().copy()
            renderer.update_scene(data, camera="top")
            right = renderer.render().copy()

            if frame == DROP_FRAMES:                      # cubes have settled
                est = bench.find_red_cube(right)
                truth = data.body("target").xpos[:2].copy()
                err = None if est is None else 1000 * np.linalg.norm(est - truth)
                result = (est, truth, err)
            left = cv2.cvtColor(left, cv2.COLOR_RGB2BGR)
            right = cv2.cvtColor(right, cv2.COLOR_RGB2BGR)
            label(left, f"3D view   clutter level {level}", 30)
            if frame < DROP_FRAMES:
                label(right, "robot camera: cubes still falling...", 30)
            else:
                est, truth, err = result
                cv2.drawMarker(right, to_pixel(truth), (255, 0, 0),
                               cv2.MARKER_CROSS, 30, 3)          # blue = truth
                if est is None:
                    label(right, "FINDER: red cube NOT FOUND", 30, (80, 80, 255))
                else:
                    cv2.circle(right, to_pixel(est), 14, (0, 220, 0), 3)  # green = guess
                    ok = err < SUCCESS_MM
                    label(right, f"error {err:.1f} mm  -> "
                          f"{'GRASP OK' if ok else 'GRASP MISSES'}", 30,
                          (0, 220, 0) if ok else (80, 80, 255))
                label(right, "blue + = truth   green o = finder", H - 15)
            both = np.hstack([left, right])
            writer.write(both)
            cv2.imshow("Robot camera + 3D view", both)
            cv2.waitKey(1)
            viewer.sync()
            if frame == DROP_FRAMES + HOLD_FRAMES - 1:
                cv2.imwrite(f"demo_level{level}.png", both)
            time.sleep(max(0, 1 / FPS - (time.time() - t0)))   # keep real time
    renderer.close()
    return result


if __name__ == "__main__":
    levels = [int(a) for a in sys.argv[1:]] or [0, 2, 5]
    writer = cv2.VideoWriter("demo.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (2 * W, H))
    for lv in levels:
        est, truth, err = run_level(lv, writer)
        print(f"level {lv}: " + ("not found" if est is None else f"error {err:.1f} mm"),
              flush=True)
    writer.release()
    cv2.destroyAllWindows()
    print("saved demo.mp4")
