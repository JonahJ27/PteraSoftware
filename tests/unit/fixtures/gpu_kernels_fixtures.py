"""This module contains functions to create ring vortex geometries for use in the GPU
kernel tests."""

import numpy as np


def _rings_from_grid(grid: np.ndarray) -> tuple[np.ndarray, ...]:
    """Returns the ring vortices of a grid of corner points, one per grid cell.

    :param grid: A (R+1,C+1,3) ndarray of floats of corner points, with the chordwise
        index first (increasing aft) and the spanwise index second.
    :return: A tuple of four (R*C,3) ndarrays of floats: the back right, front right,
        front left, and back left vertices.
    """
    front_left = grid[:-1, :-1].reshape(-1, 3)
    front_right = grid[:-1, 1:].reshape(-1, 3)
    back_right = grid[1:, 1:].reshape(-1, 3)
    back_left = grid[1:, :-1].reshape(-1, 3)
    return (
        np.ascontiguousarray(back_right),
        np.ascontiguousarray(front_right),
        np.ascontiguousarray(front_left),
        np.ascontiguousarray(back_left),
    )


def make_wing_and_wake_fixture() -> dict[str, np.ndarray]:
    """This method makes a fixture that is a flat Wing's bound ring vortices, its wavy
    wake's ring vortices (with ages and core radii, like a shed wake), the bound ring
    vortices' collocation points, and the wake's corner points (where a free wake's
    convection evaluates the velocity, so many points lie exactly on vertices).

    The Wing spans 1 m with a 0.2 m chord, in 4 chordwise and 12 spanwise ring vortices.
    The wake has 20 rows behind the trailing edge, each 0.02 m long, with a vertical
    wave of 0.01 m, in the first Airplane's geometry axes relative to the CG.

    :return: A dict with the bound ring vortices' vertices ("bound_br", "bound_fr",
        "bound_fl", "bound_bl"), strengths ("bound_strengths"), and zero core radii
        ("bound_r_c0s"); the same for the wake ("wake_br", ..., "wake_strengths",
        "wake_r_c0s") plus its ages ("wake_ages"); and the collocation points
        ("collocation_points") and wake corner points ("wake_points").
    """
    generator = np.random.default_rng(12345)
    chordwise = 4
    spanwise = 12
    wake_rows = 20
    xs = np.linspace(0.0, 0.2, chordwise + 1)
    ys = np.linspace(-0.5, 0.5, spanwise + 1)
    bound_grid = np.zeros((chordwise + 1, spanwise + 1, 3))
    bound_grid[..., 0] = xs[:, None]
    bound_grid[..., 1] = ys[None, :]

    wake_xs = 0.2 + 0.02 * np.arange(wake_rows + 1)
    wake_grid = np.zeros((wake_rows + 1, spanwise + 1, 3))
    wake_grid[..., 0] = wake_xs[:, None]
    wake_grid[..., 1] = ys[None, :]
    wake_grid[..., 2] = 0.01 * np.sin(2.0 * np.pi * (wake_xs[:, None] - 0.2) / 0.2)

    bound = _rings_from_grid(bound_grid)
    wake = _rings_from_grid(wake_grid)
    num_bound = chordwise * spanwise
    num_wake = wake_rows * spanwise

    collocation_points = 0.25 * (bound[0] + bound[1] + bound[2] + bound[3]) + 0.25 * (
        0.5 * (bound[0] + bound[3]) - 0.5 * (bound[1] + bound[2])
    )

    return {
        "bound_br": bound[0],
        "bound_fr": bound[1],
        "bound_fl": bound[2],
        "bound_bl": bound[3],
        "bound_strengths": generator.uniform(0.5, 1.5, num_bound),
        "bound_r_c0s": np.zeros((num_bound, 4)),
        "wake_br": wake[0],
        "wake_fr": wake[1],
        "wake_fl": wake[2],
        "wake_bl": wake[3],
        "wake_strengths": generator.uniform(-1.0, 1.0, num_wake),
        "wake_r_c0s": np.full((num_wake, 4), 0.006),
        "wake_ages": np.repeat(0.01 * np.arange(1, wake_rows + 1), spanwise),
        "collocation_points": np.ascontiguousarray(collocation_points),
        "wake_points": np.ascontiguousarray(wake_grid.reshape(-1, 3)),
    }


def make_cluster_fixture(num_rings: int = 64) -> dict[str, np.ndarray]:
    """This method makes a fixture that is a cluster of small ring vortices around one
    point, all within the near distance of it, so the point has more near legs in one
    slice than the near list holds (32), and a second point far from the cluster.

    :param num_rings: The number of ring vortices. The default is 64.
    :return: A dict with the ring vortices' vertices ("br", "fr", "fl", "bl"), strengths
        ("strengths"), zero core radii ("r_c0s"), and the two points ("points").
    """
    generator = np.random.default_rng(54321)
    centers = generator.uniform(-0.0005, 0.0005, (num_rings, 3)) + np.array(
        [0.3, 0.1, 0.0]
    )
    half = 0.0002
    offsets = np.array(
        [[half, half, 0.0], [-half, half, 0.0], [-half, -half, 0.0], [half, -half, 0.0]]
    )
    vertices = [np.ascontiguousarray(centers + offset) for offset in offsets]
    return {
        "br": vertices[0],
        "fr": vertices[1],
        "fl": vertices[2],
        "bl": vertices[3],
        "strengths": generator.uniform(0.5, 1.5, num_rings),
        "r_c0s": np.zeros((num_rings, 4)),
        "points": np.array([[0.3, 0.1, 0.0001], [-0.4, 0.6, 0.2]]),
    }
