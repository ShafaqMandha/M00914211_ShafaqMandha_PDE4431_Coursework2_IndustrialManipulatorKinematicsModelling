
import numpy as np

from main import (
    LINK_1_LENGTH,
    LINK_2_LENGTH,
    LINK_3_LENGTH,
    LINK_4_LENGTH,
    calculate_joint_positions
)


def test_robot_base_position():
    positions = calculate_joint_positions(45, 30, 20, -25)
    assert np.allclose(positions[0], [0, 0, 0])


def test_first_link_length():
    positions = calculate_joint_positions(45, 30, 20, -25)
    assert np.isclose(
        np.linalg.norm(positions[1] - positions[0]),
        LINK_1_LENGTH
    )


def test_second_link_length():
    positions = calculate_joint_positions(45, 30, 20, -25)
    assert np.isclose(
        np.linalg.norm(positions[2] - positions[1]),
        LINK_2_LENGTH
    )


def test_third_link_length():
    positions = calculate_joint_positions(45, 30, 20, -25)
    assert np.isclose(
        np.linalg.norm(positions[3] - positions[2]),
        LINK_3_LENGTH
    )


def test_fourth_link_length():
    positions = calculate_joint_positions(45, 30, 20, -25)
    assert np.isclose(
        np.linalg.norm(positions[4] - positions[3]),
        LINK_4_LENGTH
    )


def test_end_effector_coordinates():
    positions = calculate_joint_positions(45, 30, 20, -25)

    angles = np.radians([45, 75, 95, 70])
    lengths = [0.5, 0.4, 0.3, 0.2]

    expected_x = sum(
        length * np.cos(angle)
        for length, angle in zip(lengths, angles)
    )

    expected_z = sum(
        length * np.sin(angle)
        for length, angle in zip(lengths, angles)
    )

    expected = np.array([expected_x, 0.0, expected_z])

    assert np.allclose(positions[-1], expected, atol=1e-8)


def test_four_joint_positions():
    positions = calculate_joint_positions(45, 30, 20, -25)

    assert len(positions) == 5
