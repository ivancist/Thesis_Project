"""
Vectorised LiDAR sensor simulation.

``sensor_work`` casts 720 rays (0.5° resolution, full 360° sweep) from the
robot's position and updates the per-agent belief map in-place.

Design
------
All 720 × R = 720 × 25 sample positions are computed at once using NumPy
outer products, then wall/OOB detection is performed in a single pass over
the resulting boolean matrices.  No Python loop over rays.

The 0.5° resolution (720 rays) avoids the "gap" artefact that appears with
1° (360 rays) at the outer edge of the sensor range, where adjacent ray
endpoints are farther apart than one cell.

``collision_check`` is a separate Bresenham-based helper used by the renderer
(test_env.py) for a more faithful ray-by-ray scan.  It is NOT called during
training — ``sensor_work`` is the training path.
"""
import numpy as np


def collision_check(x0, y0, x1, y1, ground_truth, robot_belief):
    x0, y0 = round(x0), round(y0)
    x1, y1 = round(x1), round(y1)
    dx, dy = abs(x1 - x0), abs(y1 - y0)
    x, y = x0, y0
    x_inc = 1 if x1 > x0 else -1
    y_inc = 1 if y1 > y0 else -1
    error = dx - dy
    dx2, dy2 = dx * 2, dy * 2

    H, W = ground_truth.shape
    wall_hits = 0

    while 0 <= x < W and 0 <= y < H:
        k = ground_truth[y, x]

        if k == 1:
            wall_hits += 1
            if wall_hits >= 2:
                break
        elif wall_hits > 0:
            break

        robot_belief[y, x] = k

        if x == x1 and y == y1:
            break

        if error > 0:
            x += x_inc
            error -= dy2
        else:
            y += y_inc
            error += dx2

    return robot_belief


def normalize_angle(angle):
    """Normalize an angle to [0, 360) degrees."""
    return angle % 360


def sensor_work(robot_position, sensor_range, robot_belief, ground_truth):
    x0 = round(robot_position[0])
    y0 = round(robot_position[1])
    H, W = ground_truth.shape
    R = int(sensor_range)

    # Mark the robot's own cell (rays start from step 1, so step 0 is never covered)
    robot_belief[y0, x0] = ground_truth[y0, x0]

    angles = np.arange(0, 2 * np.pi, 0.5 / 180 * np.pi)  # 720 rays at 0.5° steps
    t = np.arange(1, R + 1)

    # All sample positions for every ray at once: shape (num_angles, R)
    xs = np.round(x0 + np.outer(np.cos(angles), t)).astype(np.int32)
    ys = np.round(y0 + np.outer(np.sin(angles), t)).astype(np.int32)

    in_bounds = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)

    xs_safe = np.clip(xs, 0, W - 1)
    ys_safe = np.clip(ys, 0, H - 1)
    values = ground_truth[ys_safe, xs_safe]
    values[~in_bounds] = -1  # out-of-bounds treated as blocking

    wall_hit = values == 1
    oob_hit = ~in_bounds

    # Per-ray exclusive end: include first wall surface pixel, stop at map edge
    has_wall = wall_hit.any(axis=1)
    has_oob = oob_hit.any(axis=1)
    first_wall = np.where(has_wall, wall_hit.argmax(axis=1) + 1, R)
    first_oob = np.where(has_oob, oob_hit.argmax(axis=1), R)
    end_idx = np.minimum(first_wall, first_oob)

    t_idx = np.arange(R)
    visible = (t_idx[np.newaxis, :] < end_idx[:, np.newaxis]) & in_bounds

    robot_belief[ys[visible], xs[visible]] = values[visible]

    return robot_belief