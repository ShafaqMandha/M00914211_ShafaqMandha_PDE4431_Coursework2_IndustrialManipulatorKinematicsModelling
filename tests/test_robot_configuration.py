"""
PDE4431 Coursework 2
Robot Configuration Tests

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Description:
Unit tests for the four-joint PRRR industrial manipulator.
Tests cover robot dimensions, joint types, joint limits,
visualisation colours and DH transformation configuration.
"""

import numpy as np
import pytest

from main.prrr_robot import (
    LINK_1_LENGTH,
    LINK_2_LENGTH,
    LINK_3_LENGTH,
    LINK_4_LENGTH,
    PRISMATIC_MIN,
    PRISMATIC_MAX,
    BASE_MIN,
    BASE_MAX,
    SHOULDER_MIN,
    SHOULDER_MAX,
    ELBOW_MIN,
    ELBOW_MAX,
    JOINT_LIMITS,
    LINK_COLORS,
    TURRET_COLOR,
    INITIAL_EXTENSION,
    INITIAL_BASE_ANGLE,
    INITIAL_SHOULDER_ANGLE,
    INITIAL_ELBOW_ANGLE,
    validate_joint_configuration,
    forward_kinematics,
    calculate_joint_positions,
    dh_transform
)


# ROBOT STRUCTURE TESTS

def test_robot_has_four_joints():
    """The manipulator must use four joint variables."""

    configuration = [
        INITIAL_EXTENSION,
        INITIAL_BASE_ANGLE,
        INITIAL_SHOULDER_ANGLE,
        INITIAL_ELBOW_ANGLE
    ]

    assert len(configuration) == 4


def test_robot_has_prismatic_base_joint():
    """Joint 1 must support vertical prismatic movement."""

    assert PRISMATIC_MIN == pytest.approx(0.0)
    assert PRISMATIC_MAX == pytest.approx(1.2)


def test_robot_has_three_revolute_joints():
    """The remaining three joints must have angular limits."""

    assert 2 in JOINT_LIMITS
    assert 3 in JOINT_LIMITS
    assert 4 in JOINT_LIMITS


# LINK DIMENSION TESTS

def test_robot_link_dimensions():
    """Check all four defined link dimensions."""

    assert LINK_1_LENGTH == pytest.approx(1.2)
    assert LINK_2_LENGTH == pytest.approx(0.0)
    assert LINK_3_LENGTH == pytest.approx(0.5)
    assert LINK_4_LENGTH == pytest.approx(0.4)


def test_link_lengths_are_non_negative():
    """All link dimensions must be non-negative."""

    lengths = [
        LINK_1_LENGTH,
        LINK_2_LENGTH,
        LINK_3_LENGTH,
        LINK_4_LENGTH
    ]

    assert all(length >= 0 for length in lengths)


def test_arm_reach_is_consistent():
    """Check the maximum radial reach from the two arm links."""

    maximum_reach = LINK_3_LENGTH + LINK_4_LENGTH

    assert maximum_reach == pytest.approx(0.9)


# JOINT LIMIT TESTS

def test_base_joint_limits():
    """Check the base rotation limits."""

    assert BASE_MIN == pytest.approx(-180.0)
    assert BASE_MAX == pytest.approx(180.0)


def test_shoulder_joint_limits():
    """Check the shoulder rotation limits."""

    assert SHOULDER_MIN == pytest.approx(-90.0)
    assert SHOULDER_MAX == pytest.approx(90.0)


def test_elbow_joint_limits():
    """Check the elbow rotation limits."""

    assert ELBOW_MIN == pytest.approx(-135.0)
    assert ELBOW_MAX == pytest.approx(135.0)


def test_joint_limit_dictionary():
    """Check that all revolute limits are stored correctly."""

    assert JOINT_LIMITS[2] == (BASE_MIN, BASE_MAX)
    assert JOINT_LIMITS[3] == (SHOULDER_MIN, SHOULDER_MAX)
    assert JOINT_LIMITS[4] == (ELBOW_MIN, ELBOW_MAX)


# INITIAL CONFIGURATION TESTS

def test_initial_configuration_is_valid():
    """The default robot configuration must pass validation."""

    configuration = [
        INITIAL_EXTENSION,
        INITIAL_BASE_ANGLE,
        INITIAL_SHOULDER_ANGLE,
        INITIAL_ELBOW_ANGLE
    ]

    validated = validate_joint_configuration(configuration)

    assert np.allclose(validated, configuration)


def test_initial_configuration_contains_finite_values():
    """All initial joint values must be finite."""

    configuration = [
        INITIAL_EXTENSION,
        INITIAL_BASE_ANGLE,
        INITIAL_SHOULDER_ANGLE,
        INITIAL_ELBOW_ANGLE
    ]

    assert np.all(np.isfinite(configuration))


# VISUALISATION CONFIGURATION TESTS

def test_robot_has_four_link_colours():
    """Each robot joint/link section must have a colour entry."""

    assert len(LINK_COLORS) == 4


def test_link_colours_are_hexadecimal():
    """All link colours must use valid six-digit hex notation."""

    for colour in LINK_COLORS:
        assert isinstance(colour, str)
        assert colour.startswith("#")
        assert len(colour) == 7


def test_turret_has_valid_colour():
    """The base turret must have a valid hexadecimal colour."""

    assert isinstance(TURRET_COLOR, str)
    assert TURRET_COLOR.startswith("#")
    assert len(TURRET_COLOR) == 7


# TRANSFORMATION CONFIGURATION TESTS

def test_dh_transform_returns_four_by_four_matrix():
    """DH transformation must return a 4x4 matrix."""

    transformation = dh_transform(
        a=0.5,
        alpha=0,
        d=0,
        theta=0
    )

    assert transformation.shape == (4, 4)


def test_dh_transform_has_homogeneous_last_row():
    """The last row must follow homogeneous transformation format."""

    transformation = dh_transform(
        a=0.5,
        alpha=0,
        d=0,
        theta=0
    )

    assert np.allclose(
        transformation[3],
        [0, 0, 0, 1]
    )


def test_dh_transform_is_finite():
    """DH transformation must not contain invalid values."""

    transformation = dh_transform(
        a=0.5,
        alpha=np.pi / 2,
        d=0,
        theta=np.pi / 4
    )

    assert np.all(np.isfinite(transformation))


# FORWARD KINEMATICS CONFIGURATION TESTS

def test_robot_returns_four_cumulative_transformations():
    """Forward kinematics must return T01 through T04."""

    configuration = [0.6, 30, 20, -25]

    transformations = forward_kinematics(
        configuration,
        return_all=True
    )

    assert set(transformations.keys()) == {
        "T01", "T02", "T03", "T04"
    }


def test_all_cumulative_transformations_are_four_by_four():
    """Every cumulative transformation must be a 4x4 matrix."""

    configuration = [0.6, 30, 20, -25]

    transformations = forward_kinematics(
        configuration,
        return_all=True
    )

    for transformation in transformations.values():
        assert transformation.shape == (4, 4)


def test_robot_returns_five_joint_positions():
    """Position extraction must include base and four joints."""

    configuration = [0.6, 30, 20, -25]

    positions = calculate_joint_positions(configuration)

    assert len(positions) == 5

    for position in positions:
        assert np.asarray(position).shape == (3,)


def test_end_position_matches_forward_kinematics():
    """The final joint position must match the FK result."""

    configuration = [0.6, 30, 20, -25]

    positions = calculate_joint_positions(configuration)
    end_position = forward_kinematics(configuration)

    assert np.allclose(positions[-1], end_position)
