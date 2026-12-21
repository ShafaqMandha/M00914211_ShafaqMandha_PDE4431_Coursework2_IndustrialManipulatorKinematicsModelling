
import numpy as np

from main import (
    LINK_1_LENGTH,
    LINK_2_LENGTH,
    LINK_3_LENGTH,
    calculate_joint_positions
)


def test_robot_base_position():
    base, joint_1, joint_2, end_effector = (
        calculate_joint_positions(45, 30, 20)
    )

    assert np.allclose(base, [0, 0, 0])


def test_first_link_length():
    base, joint_1, joint_2, end_effector = (
        calculate_joint_positions(45, 30, 20)
    )

    assert np.isclose(np.linalg.norm(joint_1 - base), LINK_1_LENGTH)


def test_second_link_length():
    base, joint_1, joint_2, end_effector = (
        calculate_joint_positions(45, 30, 20)
    )

    assert np.isclose(np.linalg.norm(joint_2 - joint_1), LINK_2_LENGTH)


def test_third_link_length():
    base, joint_1, joint_2, end_effector = (
        calculate_joint_positions(45, 30, 20)
    )

    assert np.isclose(
        np.linalg.norm(end_effector - joint_2),
        LINK_3_LENGTH
    )


def test_end_effector_coordinates():
    base, joint_1, joint_2, end_effector = (
        calculate_joint_positions(45, 30, 20)
    )

    expected = np.array([
        0.5 * np.cos(np.radians(45))
        + 0.4 * np.cos(np.radians(75))
        + 0.3 * np.cos(np.radians(95)),
        0.0,
        0.5 * np.sin(np.radians(45))
        + 0.4 * np.sin(np.radians(75))
        + 0.3 * np.sin(np.radians(95))
    ])

    assert np.allclose(end_effector, expected, atol=1e-8)

