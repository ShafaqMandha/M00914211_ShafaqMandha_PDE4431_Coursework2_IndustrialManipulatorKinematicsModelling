import numpy as np
import pytest

from main import (
    LINK_3_LENGTH,
    LINK_4_LENGTH,
    PRISMATIC_MIN,
    PRISMATIC_MAX,
    dh_transform,
    forward_kinematics,
    calculate_joint_positions
)


def test_dh_identity_transform():
    T = dh_transform(0, 0, 0, 0)
    assert np.allclose(T, np.eye(4))


def test_prismatic_joint_height():
    positions = calculate_joint_positions(0.6, 30, 20, -25)
    assert np.isclose(positions[1][2], 0.6)


def test_prismatic_extension_changes_height():
    low = calculate_joint_positions(0.2, 30, 20, -25)
    high = calculate_joint_positions(0.8, 30, 20, -25)

    assert np.isclose(high[1][2] - low[1][2], 0.6)


def test_prismatic_joint_limits():
    assert PRISMATIC_MIN == 0.0
    assert PRISMATIC_MAX == 1.2

    with pytest.raises(ValueError):
        forward_kinematics([-0.1, 30, 20, -25])

    with pytest.raises(ValueError):
        forward_kinematics([1.3, 30, 20, -25])


def test_shoulder_link_length():
    positions = calculate_joint_positions(0.6, 30, 20, -25)
    length = np.linalg.norm(positions[3] - positions[2])

    assert np.isclose(length, LINK_3_LENGTH)


def test_elbow_link_length():
    positions = calculate_joint_positions(0.6, 30, 20, -25)
    length = np.linalg.norm(positions[4] - positions[3])

    assert np.isclose(length, LINK_4_LENGTH)


def test_base_yaw_changes_arm_position():
    position_0 = forward_kinematics([0.6, 0, 20, -25])
    position_90 = forward_kinematics([0.6, 90, 20, -25])

    assert not np.allclose(position_0[:2], position_90[:2])


def test_forward_kinematics_returns_all_frames():
    frames = forward_kinematics(
        [0.6, 30, 20, -25],
        return_all=True
    )

    assert list(frames.keys()) == ["T01", "T02", "T03", "T04"]

    for frame in frames.values():
        assert frame.shape == (4, 4)


def test_end_position_matches_final_transformation():
    q = [0.6, 30, 20, -25]

    frames = forward_kinematics(q, return_all=True)
    position = forward_kinematics(q)

    assert np.allclose(position, frames["T04"][:3, 3])


def test_dh_translation_along_z():
    T = dh_transform(0, 0, 0.5, 0)

    expected = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0.5],
        [0, 0, 0, 1]
    ])

    assert np.allclose(T, expected)


def test_dh_translation_along_x():
    T = dh_transform(0.5, 0, 0, 0)

    expected = np.array([
        [1, 0, 0, 0.5],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

    assert np.allclose(T, expected)


def test_dh_rotation_about_z():
    T = dh_transform(0, 0, 0, np.pi / 2)

    expected = np.array([
        [0, -1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

    assert np.allclose(T, expected, atol=1e-10)


def test_dh_rotation_about_x():
    T = dh_transform(0, np.pi / 2, 0, 0)

    expected = np.array([
        [1, 0, 0, 0],
        [0, 0, -1, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1]
    ])

    assert np.allclose(T, expected, atol=1e-10)


def test_cumulative_transformation_order():
    """Verify that cumulative transforms use the correct multiplication order."""

    q = [0.6, 30, 20, -25]

    frames = forward_kinematics(q, return_all=True)

    T01 = dh_transform(0, 0, 0.6, 0)
    T12 = dh_transform(0, np.pi / 2, 0, np.radians(30))

    assert np.allclose(frames["T01"], T01)
    assert np.allclose(frames["T02"], T01 @ T12)


def test_cumulative_transformation_preserves_rotation():
    """Check that the final rotation matrix is orthogonal."""

    frames = forward_kinematics(
        [0.6, 30, 20, -25],
        return_all=True
    )

    rotation = frames["T04"][:3, :3]

    assert np.allclose(
        rotation.T @ rotation,
        np.eye(3),
        atol=1e-10
    )

    assert np.isclose(np.linalg.det(rotation), 1.0)


def test_final_transformation_is_homogeneous():
    """Check the final row of the homogeneous transformation."""

    frames = forward_kinematics(
        [0.6, 30, 20, -25],
        return_all=True
    )

    assert np.allclose(
        frames["T04"][3],
        [0, 0, 0, 1]
    )
