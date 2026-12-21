"""
PDE4431 Coursework 2
Industrial Manipulator Kinematics Modelling

Name: Shafaq Mandha
MISIS: M00914211

Added a function to calculate the positions of a three-link to the planar robot and display it in 3D using matplotlib.
"""


import numpy as np
import matplotlib.pyplot as plt

# Link lengths (metres)
LINK_1_LENGTH = 0.5
LINK_2_LENGTH = 0.4
LINK_3_LENGTH = 0.3

# Joint angles (degrees)
JOINT_1_ANGLE = 45
JOINT_2_ANGLE = 30
JOINT_3_ANGLE = 20


def calculate_joint_positions(theta1, theta2, theta3):
    """Calculate the positions of a three-link planar robot."""

    theta1 = np.radians(theta1)
    theta2 = np.radians(theta2)
    theta3 = np.radians(theta3)

    base = np.array([0.0, 0.0, 0.0])

    joint_1 = np.array([
        LINK_1_LENGTH * np.cos(theta1),
        0.0,
        LINK_1_LENGTH * np.sin(theta1)
    ])

    joint_2 = joint_1 + np.array([
        LINK_2_LENGTH * np.cos(theta1 + theta2),
        0.0,
        LINK_2_LENGTH * np.sin(theta1 + theta2)
    ])

    end_effector = joint_2 + np.array([
        LINK_3_LENGTH * np.cos(theta1 + theta2 + theta3),
        0.0,
        LINK_3_LENGTH * np.sin(theta1 + theta2 + theta3)
    ])

    return base, joint_1, joint_2, end_effector


def display_robot(theta1, theta2, theta3):

    positions = calculate_joint_positions(theta1, theta2, theta3)

    base, joint_1, joint_2, end_effector = positions

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # First link
    ax.plot(
        [base[0], joint_1[0]],
        [base[1], joint_1[1]],
        [base[2], joint_1[2]],
        linewidth=7,
        marker="o",
        label="Link 1"
    )

    # Second link
    ax.plot(
        [joint_1[0], joint_2[0]],
        [joint_1[1], joint_2[1]],
        [joint_1[2], joint_2[2]],
        linewidth=7,
        marker="o",
        label="Link 2"
    )

    # Third link
    ax.plot(
        [joint_2[0], end_effector[0]],
        [joint_2[1], end_effector[1]],
        [joint_2[2], end_effector[2]],
        linewidth=7,
        marker="o",
        label="Link 3"
    )

    ax.scatter(
        *end_effector,
        color="red",
        marker="*",
        s=200,
        label="End Effector"
    )

    ax.set_title("Three-Link Robotic Manipulator")
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_zlabel("Z Position (m)")

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.5, 0.5)
    ax.set_zlim(0, 1.3)

    ax.legend()
    ax.grid(True)

    plt.show()

    return end_effector


if __name__ == "__main__":

    print("Three-Link Robotic Manipulator")
    print("--------------------------------")

    positions = calculate_joint_positions(
        JOINT_1_ANGLE,
        JOINT_2_ANGLE,
        JOINT_3_ANGLE
    )

    print("Base:", positions[0])
    print("Joint 1:", positions[1])
    print("Joint 2:", positions[2])
    print("End Effector:", positions[3])

    display_robot(
        JOINT_1_ANGLE,
        JOINT_2_ANGLE,
        JOINT_3_ANGLE
    )
