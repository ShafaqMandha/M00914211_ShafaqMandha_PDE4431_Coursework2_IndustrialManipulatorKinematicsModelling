"""
PDE4431 Coursework 2
Forward Kinematics Tests

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Description:
Unit tests for the four-joint PRRR industrial manipulator.
Tests cover Denavit-Hartenberg transformations, prismatic
joint movement, link lengths, forward kinematics,
joint position extraction, solid link geometry and
joint configuration validation.
"""

import numpy as np
import pytest

from main.prrr_robot import (
    dh_transform,
    forward_kinematics,
    calculate_joint_positions,
    validate_joint_configuration,
    draw_link,
    PRISMATIC_MIN,
    PRISMATIC_MAX,
    LINK_1_LENGTH,
    LINK_2_LENGTH,
    LINK_3_LENGTH,
    LINK_4_LENGTH
)


# DENAVIT-HARTENBERG TESTS

def test_dh_identity_transform():
    """Zero DH parameters should produce the identity matrix."""

    result = dh_transform(0, 0, 0, 0)

    np.testing.assert_array_almost_equal(
        result,
        np.eye(4)
    )


def test_dh_translation_along_z():
    """DH offset d should translate along the Z axis."""

    result = dh_transform(0, 0, 2, 0)

    assert result[2, 3] == pytest.approx(2.0)


def test_dh_translation_along_x():
    """DH parameter a should translate along the X axis."""

    result = dh_transform(3, 0, 0, 0)

    assert result[0, 3] == pytest.approx(3.0)


def test_dh_rotation_about_z():
    """DH theta should rotate around the Z axis."""

    result = dh_transform(0, 0, 0, np.pi / 2)

    assert result[0, 0] == pytest.approx(0.0, abs=1e-10)
    assert result[1, 0] == pytest.approx(1.0)


def test_dh_rotation_about_x():
    """DH alpha should rotate around the X axis."""

    result = dh_transform(0, np.pi / 2, 0, 0)

    assert result[1, 2] == pytest.approx(-1.0)
    assert result[2, 1] == pytest.approx(1.0)


# PRISMATIC JOINT TESTS

def test_prismatic_joint_height():
    """The first joint should be positioned at its extension."""

    q = [0.6, 30, 20, -25]

    positions = calculate_joint_positions(q)

    assert positions[1][2] == pytest.approx(0.6)


def test_prismatic_extension_changes_height():
    """Changing prismatic extension should change joint height."""

    q1 = [0.3, 30, 20, -25]
    q2 = [0.8, 30, 20, -25]

    position1 = calculate_joint_positions(q1)[1]
    position2 = calculate_joint_positions(q2)[1]

    assert position2[2] > position1[2]


def test_prismatic_joint_limits():
    """Prismatic extension must remain within its defined limits."""

    with pytest.raises(ValueError):
        forward_kinematics(
            [PRISMATIC_MAX + 0.1, 30, 20, -25]
        )

    with pytest.raises(ValueError):
        forward_kinematics(
            [PRISMATIC_MIN - 0.1, 30, 20, -25]
        )


# LINK LENGTH TESTS

def test_prismatic_link_length():
    """The vertical lift length should equal the prismatic extension."""

    q = [0.6, 30, 20, -25]

    positions = calculate_joint_positions(q)

    link_length = np.linalg.norm(
        positions[1] - positions[0]
    )

    assert link_length == pytest.approx(q[0])
    assert link_length <= LINK_1_LENGTH


def test_base_connection_link_length():
    """The base yaw connection should have zero DH link length."""

    q = [0.6, 30, 20, -25]

    positions = calculate_joint_positions(q)

    link_length = np.linalg.norm(
        positions[2] - positions[1]
    )

    assert link_length == pytest.approx(LINK_2_LENGTH)


def test_shoulder_link_length():
    """Shoulder link length should match its DH parameter."""

    q = [0.6, 30, 20, -25]

    positions = calculate_joint_positions(q)

    shoulder_length = np.linalg.norm(
        positions[3] - positions[2]
    )

    assert shoulder_length == pytest.approx(LINK_3_LENGTH)


def test_elbow_link_length():
    """Elbow link length should match its DH parameter."""

    q = [0.6, 30, 20, -25]

    positions = calculate_joint_positions(q)

    elbow_length = np.linalg.norm(
        positions[4] - positions[3]
    )

    assert elbow_length == pytest.approx(LINK_4_LENGTH)


# FORWARD KINEMATICS TESTS

def test_base_yaw_changes_arm_position():
    """Changing base yaw should change the arm's XY position."""

    q1 = [0.6, 0, 20, -25]
    q2 = [0.6, 90, 20, -25]

    position1 = forward_kinematics(q1)
    position2 = forward_kinematics(q2)

    assert not np.allclose(
        position1[:2],
        position2[:2]
    )


def test_forward_kinematics_returns_all_frames():
    """All four cumulative transformation matrices should be returned."""

    q = [0.6, 30, 20, -25]

    frames = forward_kinematics(q, return_all=True)

    assert list(frames.keys()) == [
        "T01",
        "T02",
        "T03",
        "T04"
    ]

    for matrix in frames.values():
        assert matrix.shape == (4, 4)


def test_end_position_matches_final_transformation():
    """Final position should match the T04 translation."""

    q = [0.6, 30, 20, -25]

    position = forward_kinematics(q)
    frames = forward_kinematics(q, return_all=True)

    np.testing.assert_array_almost_equal(
        position,
        frames["T04"][:3, 3]
    )


def test_cumulative_transformation_order():
    """Cumulative transformations should follow DH multiplication order."""

    q = [0.6, 30, 20, -25]

    frames = forward_kinematics(q, return_all=True)

    np.testing.assert_array_almost_equal(
        np.linalg.inv(frames["T01"]) @ frames["T02"],
        dh_transform(0, np.pi / 2, 0, np.radians(q[1]))
    )

    np.testing.assert_array_almost_equal(
        np.linalg.inv(frames["T02"]) @ frames["T03"],
        dh_transform(LINK_3_LENGTH, 0, 0, np.radians(q[2]))
    )

    np.testing.assert_array_almost_equal(
        np.linalg.inv(frames["T03"]) @ frames["T04"],
        dh_transform(LINK_4_LENGTH, 0, 0, np.radians(q[3]))
    )


def test_cumulative_transformation_preserves_rotation():
    """The rotation part of each cumulative matrix should be orthogonal."""

    q = [0.6, 30, 20, -25]

    frames = forward_kinematics(q, return_all=True)

    for matrix in frames.values():
        rotation = matrix[:3, :3]

        np.testing.assert_array_almost_equal(
            rotation.T @ rotation,
            np.eye(3),
            decimal=10
        )


def test_final_transformation_is_homogeneous():
    """The final transformation should have a valid homogeneous row."""

    q = [0.6, 30, 20, -25]

    frames = forward_kinematics(q, return_all=True)

    np.testing.assert_array_almost_equal(
        frames["T04"][3, :],
        np.array([0, 0, 0, 1])
    )


# JOINT POSITION TESTS

def test_joint_positions_returns_five_coordinates():
    """The robot should return its base and four joint positions."""

    q = [0.6, 30, 20, -25]

    positions = calculate_joint_positions(q)

    assert len(positions) == 5

    for position in positions:
        assert position.shape == (3,)


def test_robot_base_remains_at_origin():
    """The robot base should remain fixed at the origin."""

    q = [0.6, 30, 20, -25]

    positions = calculate_joint_positions(q)

    np.testing.assert_array_almost_equal(
        positions[0],
        np.array([0.0, 0.0, 0.0])
    )


def test_prismatic_joint_position_matches_extension():
    """The first joint position should reflect prismatic extension."""

    extension = 0.8
    q = [extension, 30, 20, -25]

    positions = calculate_joint_positions(q)

    assert positions[1][2] == pytest.approx(extension)


# LINK GEOMETRY TESTS

def test_link_geometry_has_correct_length():
    """A link's endpoint distance should equal its geometric length."""

    start = np.array([0.0, 0.0, 0.0])
    end = np.array([0.0, 0.0, 2.0])

    length = np.linalg.norm(end - start)

    assert length == pytest.approx(2.0)


def test_link_geometry_supports_diagonal_positions():
    """Links should support arbitrary 3D endpoint positions."""

    start = np.array([0.0, 0.0, 0.0])
    end = np.array([1.0, 2.0, 2.0])

    length = np.linalg.norm(end - start)

    assert length == pytest.approx(3.0)


def test_link_geometry_rejects_invalid_coordinates():
    """Link geometry should reject endpoints that are not 3D."""

    class MockAxis:
        def plot_surface(self, *args, **kwargs):
            pass

    start = np.array([0.0, 0.0])
    end = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        draw_link(
            MockAxis(),
            start,
            end,
            "blue"
        )


# JOINT CONFIGURATION VALIDATION TESTS - COMMIT 10

def test_valid_joint_configuration():
    """A valid four-joint configuration should be accepted."""

    q = [0.6, 30, 20, -25]

    result = validate_joint_configuration(q)

    assert len(result) == 4

    np.testing.assert_array_equal(
        result,
        q
    )


def test_joint_configuration_rejects_wrong_number_of_values():
    """Configurations must contain exactly four joint variables."""

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 30, 20])


def test_joint_configuration_rejects_non_numeric_values():
    """Joint variables must be numerical."""

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 30, "invalid", -25])


def test_joint_configuration_rejects_non_finite_values():
    """Joint variables cannot contain NaN or infinity."""

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 30, np.nan, -25])

    with pytest.raises(ValueError):
        validate_joint_configuration([0.6, 30, np.inf, -25])
