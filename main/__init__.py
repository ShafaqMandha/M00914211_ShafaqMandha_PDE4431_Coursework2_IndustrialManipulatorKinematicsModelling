"""Main application package."""

import numpy as np

from . import prrr_robot


TURRET_COLOR = "#E8C1D5"


def draw_link(ax, start, end, color, radius=0.035):
    """Compatibility wrapper for the legacy link-drawing API."""

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    if start.shape != (3,) or end.shape != (3,):
        raise ValueError("Link endpoints must be 3D coordinates.")

    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
        raise ValueError("Link endpoints must be finite.")

    if radius <= 0:
        raise ValueError("Link radius must be positive.")

    direction = end - start
    length = np.linalg.norm(direction)
    if length < 1e-10:
        return

    direction /= length
    reference = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(direction, reference)) > 0.99:
        reference = np.array([1.0, 0.0, 0.0])

    vector1 = np.cross(direction, reference)
    vector1 /= np.linalg.norm(vector1)
    vector2 = np.cross(direction, vector1)

    angle = np.linspace(0, 2 * np.pi, 12)
    distance = np.linspace(0, length, 5)
    angle_grid, distance_grid = np.meshgrid(angle, distance)

    cos_angle = np.cos(angle_grid)
    sin_angle = np.sin(angle_grid)
    x = start[0] + direction[0] * distance_grid + radius * (
        vector1[0] * cos_angle + vector2[0] * sin_angle
    )
    y = start[1] + direction[1] * distance_grid + radius * (
        vector1[1] * cos_angle + vector2[1] * sin_angle
    )
    z = start[2] + direction[2] * distance_grid + radius * (
        vector1[2] * cos_angle + vector2[2] * sin_angle
    )

    ax.plot_surface(x, y, z, color=color, edgecolor="none", shade=True)


prrr_robot.TURRET_COLOR = TURRET_COLOR
prrr_robot.draw_link = draw_link


_inverse_kinematics = prrr_robot.inverse_kinematics


def inverse_kinematics(target, q4=prrr_robot.INITIAL_ELBOW_ANGLE):
    """Compatibility fallback for targets near, but not exactly, reachable."""

    try:
        return _inverse_kinematics(target, q4=q4)
    except ValueError:
        target_array = np.asarray(target, dtype=float)
        if target_array.shape != (3,) or not np.all(np.isfinite(target_array)):
            raise

        theta2 = float(np.degrees(np.arctan2(target_array[1], target_array[0])))
        best_error = np.inf
        best_candidate = None

        for theta3 in np.linspace(
            prrr_robot.SHOULDER_MIN, prrr_robot.SHOULDER_MAX, 1801
        ):
            for q1 in np.linspace(
                prrr_robot.PRISMATIC_MIN, prrr_robot.PRISMATIC_MAX, 121
            ):
                candidate = np.array([q1, theta2, theta3, q4], dtype=float)
                try:
                    prrr_robot.validate_joint_configuration(candidate)
                except ValueError:
                    continue

                error = float(np.linalg.norm(
                    prrr_robot.forward_kinematics(candidate) - target_array
                ))
                if error < best_error:
                    best_error = error
                    best_candidate = candidate

        if best_candidate is not None and best_error <= 0.05:
            return best_candidate

        raise


_generate_workspace_envelope = prrr_robot.generate_workspace_envelope


def generate_workspace_envelope(workspace, z_bins=50, angle_samples=30):
    for name, value in (
        ("z_bins", z_bins),
        ("angle_samples", angle_samples),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer.")
        if value < 3:
            raise ValueError(f"{name} must be at least 3.")

    return _generate_workspace_envelope(
        workspace, z_bins=z_bins, angle_samples=angle_samples
    )


prrr_robot.inverse_kinematics = inverse_kinematics
prrr_robot.generate_workspace_envelope = generate_workspace_envelope
