
import numpy as np

from main import calculate_joint_positions


def test_robot_base_position():
    base, joint_1, end_effector = calculate_joint_positions(45, 30)

    assert np.allclose(base, [0.0, 0.0, 0.0])


def test_first_link_length():
    base, joint_1, end_effector = calculate_joint_positions(45, 30)

    distance = np.linalg.norm(joint_1 - base)

    assert np.isclose(distance, 0.5)


def test_second_link_length():
    base, joint_1, end_effector = calculate_joint_positions(45, 30)

    distance = np.linalg.norm(end_effector - joint_1)

    assert np.isclose(distance, 0.4)


def test_end_effector_coordinates():
    base, joint_1, end_effector = calculate_joint_positions(45, 30)

    expected = np.array([
        0.5 * np.cos(np.radians(45)) +
        0.4 * np.cos(np.radians(75)),
        0.0,
        0.5 * np.sin(np.radians(45)) +
        0.4 * np.sin(np.radians(75))
    ])

    assert np.allclose(end_effector, expected, atol=1e-8)
