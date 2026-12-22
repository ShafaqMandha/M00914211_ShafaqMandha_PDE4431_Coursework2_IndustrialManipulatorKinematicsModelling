"""
PDE4431 Coursework 2
Trajectory Planning Tests

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Description:
Unit tests for smooth joint-space trajectory planning
of the four-joint PRRR industrial manipulator.

Tests cover:
- Quintic smoothstep interpolation.
- Initial and final interpolation values.
- Intermediate interpolation values.
- Smooth and monotonic interpolation.
- Invalid interpolation inputs.
- Trajectory dimensions and generation.
- Initial and final joint configurations.
- Joint limit compliance.
- Monotonic joint movement.
- Invalid starting and ending configurations.
- Invalid trajectory point counts.
- Constant trajectories for identical configurations.
"""


# ==============================================================================
# IMPORTS
# ==============================================================================

import numpy as np
import pytest

from main.prrr_robot import (
    smoothstep,
    plan_joint_trajectory,
    validate_joint_configuration
)


# ==============================================================================
# QUINTIC SMOOTHSTEP INTERPOLATION TESTS
# ==============================================================================

def test_smoothstep_start():
    """Interpolation must begin at zero."""

    assert smoothstep(0.0) == pytest.approx(0.0)


def test_smoothstep_end():
    """Interpolation must finish at one."""

    assert smoothstep(1.0) == pytest.approx(1.0)


def test_smoothstep_midpoint():
    """Quintic interpolation must reach 0.5 at the midpoint."""

    assert smoothstep(0.5) == pytest.approx(0.5)


def test_smoothstep_intermediate_value():
    """Check the quintic interpolation formula at an intermediate value."""

    t = 0.25

    expected = 10 * t**3 - 15 * t**4 + 6 * t**5

    assert smoothstep(t) == pytest.approx(expected)


def test_smoothstep_monotonic():
    """Interpolation must increase continuously from zero to one."""

    time_values = np.linspace(0.0, 1.0, 101)

    interpolation_values = np.array([
        smoothstep(t) for t in time_values
    ])

    differences = np.diff(interpolation_values)

    assert np.all(differences >= 0)


def test_smoothstep_rejects_invalid_time():
    """Interpolation must reject values outside zero to one."""

    with pytest.raises(ValueError):
        smoothstep(-0.1)

    with pytest.raises(ValueError):
        smoothstep(1.1)


def test_smoothstep_rejects_non_finite_time():
    """Interpolation must reject NaN and infinite values."""

    with pytest.raises(ValueError):
        smoothstep(np.nan)

    with pytest.raises(ValueError):
        smoothstep(np.inf)


def test_smoothstep_rejects_non_numeric_time():
    """Interpolation must reject non-numeric input."""

    with pytest.raises(ValueError):
        smoothstep("invalid")


# ==============================================================================
# TRAJECTORY GENERATION TESTS
# ==============================================================================

def test_trajectory_has_correct_shape():
    """Trajectory must contain the requested number of four-joint points."""

    start = [0.6, 30, 20, -25]
    end = [1.0, 60, 35, -50]

    trajectory = plan_joint_trajectory(
        start,
        end,
        num_points=50
    )

    assert trajectory.shape == (50, 4)


def test_trajectory_starts_at_initial_configuration():
    """First trajectory point must equal the starting configuration."""

    start = [0.6, 30, 20, -25]
    end = [1.0, 60, 35, -50]

    trajectory = plan_joint_trajectory(
        start,
        end,
        num_points=20
    )

    assert np.allclose(trajectory[0], start)


def test_trajectory_finishes_at_final_configuration():
    """Last trajectory point must equal the ending configuration."""

    start = [0.6, 30, 20, -25]
    end = [1.0, 60, 35, -50]

    trajectory = plan_joint_trajectory(
        start,
        end,
        num_points=20
    )

    assert np.allclose(trajectory[-1], end)


def test_trajectory_respects_joint_limits():
    """Every generated configuration must respect the joint limits."""

    start = [0.6, 30, 20, -25]
    end = [1.0, 60, 35, -50]

    trajectory = plan_joint_trajectory(
        start,
        end,
        num_points=50
    )

    for configuration in trajectory:
        validate_joint_configuration(configuration)


def test_trajectory_is_monotonic_for_increasing_joint():
    """An increasing joint must not reverse direction during interpolation."""

    start = [0.2, 10, 10, -20]
    end = [1.0, 60, 40, 20]

    trajectory = plan_joint_trajectory(
        start,
        end,
        num_points=50
    )

    differences = np.diff(trajectory[:, 0])

    assert np.all(differences >= 0)


def test_trajectory_is_monotonic_for_decreasing_joint():
    """A decreasing joint must not reverse direction during interpolation."""

    start = [1.0, 60, 40, 20]
    end = [0.2, 10, 10, -20]

    trajectory = plan_joint_trajectory(
        start,
        end,
        num_points=50
    )

    differences = np.diff(trajectory[:, 0])

    assert np.all(differences <= 0)


# ==============================================================================
# TRAJECTORY SMOOTHNESS TESTS
# ==============================================================================

def test_trajectory_has_zero_endpoint_velocity():
    """
    Quintic interpolation should have zero velocity at both endpoints.

    Numerical differences are used to approximate joint velocity.
    """

    start = [0.2, 10, 10, -20]
    end = [1.0, 60, 40, 20]

    trajectory = plan_joint_trajectory(
        start,
        end,
        num_points=101
    )

    velocity = np.diff(trajectory, axis=0)

    assert np.allclose(velocity[0], 0.0, atol=1e-5)
    assert np.allclose(velocity[-1], 0.0, atol=1e-5)


def test_trajectory_has_smooth_endpoint_acceleration():
    """
    Quintic interpolation should have approximately zero acceleration
    at the beginning and end of the trajectory.
    """

    start = [0.2, 10, 10, -20]
    end = [1.0, 60, 40, 20]

    trajectory = plan_joint_trajectory(
        start,
        end,
        num_points=101
    )

    acceleration = np.diff(trajectory, n=2, axis=0)

    assert np.allclose(acceleration[0], 0.0, atol=1e-4)
    assert np.allclose(acceleration[-1], 0.0, atol=1e-4)


# ==============================================================================
# INVALID TRAJECTORY CONFIGURATION TESTS
# ==============================================================================

def test_trajectory_rejects_invalid_start_configuration():
    """Invalid starting joint values must be rejected."""

    with pytest.raises(ValueError):
        plan_joint_trajectory(
            [1.5, 30, 20, -25],
            [1.0, 60, 35, -50]
        )


def test_trajectory_rejects_invalid_end_configuration():
    """Invalid ending joint values must be rejected."""

    with pytest.raises(ValueError):
        plan_joint_trajectory(
            [0.6, 30, 20, -25],
            [1.0, 60, 100, -50]
        )


def test_trajectory_rejects_non_finite_configuration():
    """Trajectories must reject configurations containing non-finite values."""

    with pytest.raises(ValueError):
        plan_joint_trajectory(
            [0.6, np.nan, 20, -25],
            [1.0, 60, 35, -50]
        )


# ==============================================================================
# TRAJECTORY POINT COUNT VALIDATION TESTS
# ==============================================================================

def test_trajectory_requires_at_least_two_points():
    """A trajectory needs at least two configurations."""

    with pytest.raises(ValueError):
        plan_joint_trajectory(
            [0.6, 30, 20, -25],
            [1.0, 60, 35, -50],
            num_points=1
        )


def test_trajectory_rejects_non_integer_point_count():
    """Trajectory point count must be an integer."""

    with pytest.raises(ValueError):
        plan_joint_trajectory(
            [0.6, 30, 20, -25],
            [1.0, 60, 35, -50],
            num_points=10.5
        )


def test_trajectory_rejects_zero_points():
    """A trajectory cannot contain zero points."""

    with pytest.raises(ValueError):
        plan_joint_trajectory(
            [0.6, 30, 20, -25],
            [1.0, 60, 35, -50],
            num_points=0
        )


def test_trajectory_rejects_negative_points():
    """A trajectory cannot contain a negative number of points."""

    with pytest.raises(ValueError):
        plan_joint_trajectory(
            [0.6, 30, 20, -25],
            [1.0, 60, 35, -50],
            num_points=-10
        )


# ==============================================================================
# SPECIAL TRAJECTORY CASES
# ==============================================================================

def test_identical_configurations_produce_constant_trajectory():
    """Identical start and end configurations must remain unchanged."""

    configuration = [0.6, 30, 20, -25]

    trajectory = plan_joint_trajectory(
        configuration,
        configuration,
        num_points=15
    )

    expected = np.tile(configuration, (15, 1))

    assert np.allclose(trajectory, expected)


def test_trajectory_contains_only_finite_values():
    """All generated trajectory coordinates must be finite."""

    start = [0.6, 30, 20, -25]
    end = [1.0, 60, 35, -50]

    trajectory = plan_joint_trajectory(
        start,
        end,
        num_points=50
    )

    assert np.all(np.isfinite(trajectory))

