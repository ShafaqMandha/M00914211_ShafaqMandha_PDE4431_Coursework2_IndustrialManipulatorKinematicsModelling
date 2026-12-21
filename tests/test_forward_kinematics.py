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
    """DH transformation with zero parameters should be identity."""

    T = dh_transform(0, 0, 0, 0)

    assert np.allclose(T, np.eye(4))


def test_prismatic_joint_height():
    """Prismatic joint should move vertically by its extension."""

    positions = calculate_joint_positions(0.6, 30, 20, -25)

    assert np.isclose(positions[1][2], 0.6)


def test_prismatic_extension_changes_height():
    """Changing q1 should change the vertical position."""

    low = calculate_joint_positions(0.2, 30, 20, -25)
    high = calculate_joint_positions(0.8, 30, 20, -25)

    assert np.isclose(
        high[1][2] - low[1][2],
        0.6
    )


def test_prismatic_joint_limits():
    """Prismatic extension must remain within its limits."""

    assert PRISMATIC_MIN == 0.0
    assert PRISMATIC_MAX == 1.2

    with pytest.raises(ValueError):
        forward_kinematics([-0.1, 30, 20, -25])

    with pytest.raises(ValueError):
        forward_kinematics([1.3, 30, 20, -25])


def test_shoulder_link_length():
    """Shoulder link should retain its DH length of 0.5 m."""

    positions = calculate_joint_positions(0.6, 30, 20, -25)

    length = np.linalg.norm(
        positions[3] - positions[2]
    )

    assert np.isclose(length, LINK_3_LENGTH)


def test_elbow_link_length():
    """Elbow link should retain its DH length of 0.4 m."""

    positions = calculate_joint_positions(0.6, 30, 20, -25)

    length = np.linalg.norm(
        positions[4] - positions[3]
    )

    assert np.isclose(length, LINK_4_LENGTH)


def test_base_yaw_changes_arm_position():
    """Changing base yaw should rotate the arm around the vertical axis."""

    position_0 = forward_kinematics([0.6, 0, 20, -25])
    position_90 = forward_kinematics([0.6, 90, 20, -25])

    assert not np.allclose(position_0[:2], position_90[:2])


def test_forward_kinematics_returns_all_frames():
    """Four joints should produce five transformation frames."""

    frames = forward_kinematics(
        [0.6, 30, 20, -25],
        return_all=True
    )

    assert len(frames) == 5

    for frame in frames:
        assert frame.shape == (4, 4)


def test_end_position_matches_final_transformation():
    """Final position should match the last cumulative DH transform."""

    q = [0.6, 30, 20, -25]

    frames = forward_kinematics(q, return_all=True)
    position = forward_kinematics(q)

    assert np.allclose(
        position,
        frames[-1][:3, 3]
    )


def test_dh_translation_along_z():
    """Test translation along the Z axis."""

    T = dh_transform(
        a=0,
        alpha=0,
        d=0.5,
        theta=0
    )

    expected = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0.5],
        [0, 0, 0, 1]
    ])

    assert np.allclose(T, expected)


def test_dh_translation_along_x():
    """Test link length translation along the X axis."""

    T = dh_transform(
        a=0.5,
        alpha=0,
        d=0,
        theta=0
    )

    expected = np.array([
        [1, 0, 0, 0.5],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1]
    ])

    assert np.allclose(T, expected)


def test_dh_rotation_about_z():
    """Test a 90-degree rotation about the Z axis."""

    T = dh_transform(
        a=0,
        alpha=0,
        d=0,
        theta=np.pi / 2
    )

    expected = np.array([
        [0, -1, 0, 0],
        [1,  0, 0, 0],
        [0,  0, 1, 0],
        [0,  0, 0, 1]
    ])

    assert np.allclose(T, expected, atol=1e-10)


def test_dh_rotation_about_x():
    """Test a 90-degree link twist about the X axis."""

    T = dh_transform(
        a=0,
        alpha=np.pi / 2,
        d=0,
        theta=0
    )

    expected = np.array([
        [1, 0,  0, 0],
        [0, 0, -1, 0],
        [0, 1,  0, 0],
        [0, 0,  0, 1]
    ])

    assert np.allclose(T, expected, atol=1e-10)

