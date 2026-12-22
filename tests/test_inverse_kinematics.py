"""
PDE4431 Coursework 2
Inverse Kinematics Tests

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Description:
Unit tests for the inverse kinematics of the four-joint
PRRR industrial manipulator. Tests cover joint configuration
recovery, target position accuracy, base rotation, elbow
angle input, workspace reachability and validation of
invalid target coordinates.
"""

import numpy as np
import pytest

from main.prrr_robot import (
    inverse_kinematics,
    forward_kinematics,
    validate_joint_configuration,
    INITIAL_EXTENSION,
    INITIAL_BASE_ANGLE,
    INITIAL_SHOULDER_ANGLE,
    INITIAL_ELBOW_ANGLE
)


# BASIC INVERSE KINEMATICS TESTS

def test_inverse_kinematics_returns_four_joint_values():
    """Test that inverse kinematics returns four joint variables."""

    target = forward_kinematics([0.6, 30, 20, -25])

    result = inverse_kinematics(target, q4=-25)

    assert result.shape == (4,)


def test_inverse_kinematics_returns_valid_configuration():
    """Test that the calculated solution respects joint limits."""

    target = forward_kinematics([0.6, 30, 20, -25])

    result = inverse_kinematics(target, q4=-25)

    validated = validate_joint_configuration(result)

    assert np.allclose(result, validated)


def test_inverse_kinematics_reaches_target():
    """Test that the calculated joints reproduce the target XYZ."""

    original_configuration = [0.6, 30, 20, -25]

    target = forward_kinematics(original_configuration)

    calculated_configuration = inverse_kinematics(
        target,
        q4=original_configuration[3]
    )

    calculated_position = forward_kinematics(
        calculated_configuration
    )

    assert np.allclose(
        calculated_position,
        target,
        atol=1e-7
    )


# JOINT ANGLE TESTS

def test_inverse_kinematics_base_rotation():
    """Test recovery of base rotation."""

    original_configuration = [0.6, 45, 20, -25]

    target = forward_kinematics(original_configuration)

    result = inverse_kinematics(target, q4=-25)

    assert result[1] == pytest.approx(45.0)


def test_inverse_kinematics_elbow_input():
    """Test that the supplied elbow angle is retained."""

    target = forward_kinematics([0.6, 30, 20, -25])

    result = inverse_kinematics(target, q4=40)

    assert result[3] == pytest.approx(40.0)


# REACHABILITY TESTS

def test_inverse_kinematics_rejects_unreachable_radius():
    """Reject a target outside the radial workspace."""

    with pytest.raises(ValueError):
        inverse_kinematics([2.0, 0.0, 0.6])


def test_inverse_kinematics_rejects_unreachable_height():
    """Reject a target requiring invalid prismatic extension."""

    with pytest.raises(ValueError):
        inverse_kinematics([0.9, 0.0, 3.0])


def test_inverse_kinematics_rejects_invalid_target_shape():
    """Reject targets that do not contain three coordinates."""

    with pytest.raises(ValueError):
        inverse_kinematics([0.5, 0.2])

    with pytest.raises(ValueError):
        inverse_kinematics([0.5, 0.2, 0.6, 0.1])


def test_inverse_kinematics_rejects_non_finite_target():
    """Reject NaN and infinite target coordinates."""

    with pytest.raises(ValueError):
        inverse_kinematics([np.nan, 0.2, 0.6])

    with pytest.raises(ValueError):
        inverse_kinematics([0.5, np.inf, 0.6])


def test_inverse_kinematics_rejects_invalid_elbow_angle():
    """Reject elbow input outside the joint limits."""

    target = forward_kinematics([0.6, 30, 20, -25])

    with pytest.raises(ValueError):
        inverse_kinematics(target, q4=140)


# INITIAL CONFIGURATION TEST

def test_inverse_kinematics_initial_robot_position():
    """Test inverse kinematics using the initial robot configuration."""

    original_configuration = [
        INITIAL_EXTENSION,
        INITIAL_BASE_ANGLE,
        INITIAL_SHOULDER_ANGLE,
        INITIAL_ELBOW_ANGLE
    ]

    target = forward_kinematics(original_configuration)

    result = inverse_kinematics(
        target,
        q4=INITIAL_ELBOW_ANGLE
    )

    assert np.allclose(
        forward_kinematics(result),
        target,
        atol=1e-7
    )
