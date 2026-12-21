"""
PDE4431 Coursework 2
Inverse Kinematics Tests

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Description:
Unit tests for the four-joint PRRR industrial manipulator.
Tests cover inverse kinematics calculations, recovery of
joint configurations, target position verification,
workspace reachability and invalid target validation.
"""

import numpy as np
import pytest

from main import (
    smoothstep,
    plan_joint_trajectory,
    validate_joint_configuration
)


# SMOOTHSTEP TESTS

def test_smoothstep_start():
    """Interpolation must begin at zero."""

    assert smoothstep(0.0) == pytest.approx(0.0)


def test_smoothstep_end():
    """Interpolation must finish at one."""

    assert smoothstep(1.0) == pytest.approx(1.0)


def test_smoothstep_midpoint():
    """Interpolation must reach 0.5 at the midpoint."""

    assert smoothstep(0.5) == pytest.approx(0.5)


def test_smoothstep_rejects_invalid_time():
    """Interpolation must reject values outside zero to one."""

    with pytest.raises(ValueError):
        smoothstep(-0.1)

    with pytest.raises(ValueError):
        smoothstep(1.1)


# TRAJECTORY GENERATION TESTS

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
    """First trajectory point must equal the start configuration."""

    start = [0.6, 30, 20, -25]
    end = [1.0, 60, 35, -50]

    trajectory = plan_joint_trajectory(start, end, 20)

    assert np.allclose(trajectory[0], start)


def test_trajectory_finishes_at_final_configuration():
    """Last trajectory point must equal the end configuration."""

    start = [0.6, 30, 20, -25]
    end = [1.0, 60, 35, -50]

    trajectory = plan_joint_trajectory(start, end, 20)

    assert np.allclose(trajectory[-1], end)


def test_trajectory_respects_joint_limits():
    """Every generated configuration must respect joint limits."""

    start = [0.6, 30, 20, -25]
    end = [1.0, 60, 35, -50]

    trajectory = plan_joint_trajectory(start, end, 50)

    for configuration in trajectory:
        validate_joint_configuration(configuration)


def test_trajectory_is_monotonic_for_increasing_joint():
    """A joint moving between increasing values must not reverse direction."""

    start = [0.2, 10, 10, -20]
    end = [1.0, 60, 40, 20]

    trajectory = plan_joint_trajectory(start, end, 50)

    differences = np.diff(trajectory[:, 0])

    assert np.all(differences >= 0)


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
