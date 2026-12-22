"""
PDE4431 Coursework 2
Joint Limit Tests

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Description:
Unit tests for the four-joint PRRR industrial manipulator.

Tests cover:
- Valid joint configurations.
- Prismatic joint limits.
- Base rotation limits.
- Shoulder rotation limits.
- Elbow rotation limits.
- Joint limit boundary values.
- Invalid joint configurations.
- Non-finite and non-numeric values.
- Dedicated joint limit checking.
"""

import pytest
import numpy as np

from main.prrr_robot import (
    validate_joint_configuration,
    check_joint_limits,
    PRISMATIC_MIN,
    PRISMATIC_MAX,
    BASE_MIN,
    BASE_MAX,
    SHOULDER_MIN,
    SHOULDER_MAX,
    ELBOW_MIN,
    ELBOW_MAX
)


# ==============================================================================
# VALID JOINT CONFIGURATION TESTS
# ==============================================================================

def test_valid_joint_configuration():
    """Test a valid four-joint configuration."""

    q = [0.6, 30.0, 20.0, -25.0]

    result = validate_joint_configuration(q)

    assert np.allclose(result, q)


def test_joint_limit_boundary_values():
    """Test configurations at all joint limit boundaries."""

    configurations = [
        [PRISMATIC_MIN, BASE_MIN, SHOULDER_MIN, ELBOW_MIN],
        [PRISMATIC_MAX, BASE_MAX, SHOULDER_MAX, ELBOW_MAX]
    ]

    for q in configurations:
        result = validate_joint_configuration(q)
        assert result.shape == (4,)


# ==============================================================================
# PRISMATIC JOINT TESTS
# ==============================================================================

def test_prismatic_joint_lower_limit():
    """Test minimum prismatic extension."""

    q = [PRISMATIC_MIN, 0, 0, 0]

    assert validate_joint_configuration(q)[0] == PRISMATIC_MIN


def test_prismatic_joint_upper_limit():
    """Test maximum prismatic extension."""

    q = [PRISMATIC_MAX, 0, 0, 0]

    assert validate_joint_configuration(q)[0] == PRISMATIC_MAX


def test_prismatic_joint_outside_limits():
    """Reject prismatic extension outside its limits."""

    with pytest.raises(ValueError):
        validate_joint_configuration([-0.1, 0, 0, 0])

    with pytest.raises(ValueError):
        validate_joint_configuration([1.3, 0, 0, 0])


# ==============================================================================
# BASE JOINT TESTS
# ==============================================================================

def test_base_joint_limits():
    """Test the base rotation boundaries."""

    validate_joint_configuration([0.6, BASE_MIN, 0, 0])
    validate_joint_configuration([0.6, BASE_MAX, 0, 0])


def test_base_joint_outside_limits():
    """Reject base rotation outside its limits."""

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, -181, 0, 0])

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 181, 0, 0])


# ==============================================================================
# SHOULDER JOINT TESTS
# ==============================================================================

def test_shoulder_joint_limits():
    """Test the shoulder rotation boundaries."""

    validate_joint_configuration([0.6, 0, SHOULDER_MIN, 0])
    validate_joint_configuration([0.6, 0, SHOULDER_MAX, 0])


def test_shoulder_joint_outside_limits():
    """Reject shoulder rotation outside its limits."""

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 0, -91, 0])

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 0, 91, 0])


# ==============================================================================
# ELBOW JOINT TESTS
# ==============================================================================

def test_elbow_joint_limits():
    """Test the elbow rotation boundaries."""

    validate_joint_configuration([0.6, 0, 0, ELBOW_MIN])
    validate_joint_configuration([0.6, 0, 0, ELBOW_MAX])


def test_elbow_joint_outside_limits():
    """Reject elbow rotation outside its limits."""

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 0, 0, -136])

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 0, 0, 136])


# ==============================================================================
# INVALID CONFIGURATION TESTS
# ==============================================================================

def test_configuration_with_wrong_number_of_joints():
    """Reject configurations with an incorrect number of joints."""

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 30, 20])

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 30, 20, -25, 10])


def test_configuration_with_non_finite_values():
    """Reject NaN and infinite joint values."""

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, np.nan, 20, -25])

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 30, np.inf, -25])


def test_configuration_with_non_numeric_values():
    """Reject non-numeric joint values."""

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, "invalid", 20, -25])


# ==============================================================================
# DEDICATED JOINT LIMIT CHECKING TESTS
# ==============================================================================

def test_check_joint_limits_valid_configuration():
    """Accept a valid joint configuration."""

    q = [0.6, 30.0, 20.0, -25.0]

    assert check_joint_limits(q) is True


def test_check_joint_limits_boundary_configuration():
    """Accept configurations at the exact joint boundaries."""

    minimum_configuration = [
        PRISMATIC_MIN,
        BASE_MIN,
        SHOULDER_MIN,
        ELBOW_MIN
    ]

    maximum_configuration = [
        PRISMATIC_MAX,
        BASE_MAX,
        SHOULDER_MAX,
        ELBOW_MAX
    ]

    assert check_joint_limits(minimum_configuration) is True
    assert check_joint_limits(maximum_configuration) is True


def test_check_joint_limits_invalid_configuration():
    """Reject configurations that violate joint limits."""

    with pytest.raises(ValueError):
        check_joint_limits([-0.1, 0, 0, 0])

    with pytest.raises(ValueError):
        check_joint_limits([0.6, 0, 91, 0])


def test_check_joint_limits_non_finite_configuration():
    """Reject non-finite joint values."""

    with pytest.raises(ValueError):
        check_joint_limits([0.6, np.nan, 20, -25])
