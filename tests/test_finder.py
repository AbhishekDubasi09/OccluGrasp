"""Checks for the cube finder and the scene generator (no rendering needed)."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from bench import CAM_Z, FOVY, H, HALF, LEVELS, W, find_red_cube, make_scene  # noqa: E402

FOCAL = (H / 2) / np.tan(np.radians(FOVY) / 2)


def image_with_square(u, v, rgb, half=20):
    img = np.full((H, W, 3), 200, np.uint8)
    img[v - half:v + half + 1, u - half:u + half + 1] = rgb
    return img


@pytest.mark.parametrize("u,v", [(320, 240), (420, 180), (200, 330)])
def test_red_square_maps_to_table_position(u, v):
    est = find_red_cube(image_with_square(u, v, (217, 13, 13)))
    depth = CAM_Z - 2 * HALF
    expected = [(u - W / 2) / FOCAL * depth, -(v - H / 2) / FOCAL * depth]
    assert est == pytest.approx(expected, abs=0.001)


@pytest.mark.parametrize("colour", [(242, 115, 13), (26, 179, 26), (26, 51, 217)])
def test_other_colours_are_ignored(colour):
    assert find_red_cube(image_with_square(320, 240, colour)) is None


def test_tiny_red_speck_is_ignored():
    assert find_red_cube(image_with_square(320, 240, (217, 13, 13), half=1)) is None


@pytest.mark.parametrize("level", sorted(LEVELS))
def test_scene_matches_level_table(level):
    cubes, _ = make_scene(level, np.random.default_rng(1000 * level))
    n_extra, n_on_target, n_orange = LEVELS[level]
    assert len(cubes) == 1 + n_extra + n_on_target + n_orange
    assert len({name for name, *_ in cubes}) == len(cubes)
