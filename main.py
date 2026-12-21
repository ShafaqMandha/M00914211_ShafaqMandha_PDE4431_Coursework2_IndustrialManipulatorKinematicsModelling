"""
PDE4431 Coursework 2
Industrial Manipulator Kinematics Modelling

Name: Shafaq Mandha
MISIS: M00914211

Added a function to calculate the positions of a four-link to the planar robot and display it in 3D using matplotlib.
"""



import numpy as np
import matplotlib.pyplot as plt

# Link lengths (metres)
LINK_1_LENGTH = 0.5
LINK_2_LENGTH = 0.4
LINK_3_LENGTH = 0.3
LINK_4_LENGTH = 0.2

# Joint angles (degrees)
JOINT_1_ANGLE = 45
JOINT_2_ANGLE = 30
JOINT_3_ANGLE = 20
JOINT_4_ANGLE = -25


def calculate_joint_positions(theta1, theta2, theta3, theta4):
    """Calculate positions for a four-link planar manipulator."""

    angles = np.radians([theta1, theta2, theta3, theta4])

    lengths = [
        LINK_1_LENGTH,
        LINK_2_LENGTH,
        LINK_3_LENGTH,
        LINK_4_LENGTH
    ]

    base = np.array([0.0, 0.0, 0.0])
    positions = [base]

    cumulative_angle = 0.0

    for length, angle in zip(lengths, angles):
        cumulative_angle += angle

        previous_position = positions[-1]

        next_position = previous_position + np.array([
            length * np.cos(cumulative_angle),
            0.0,
            length * np.sin(cumulative_angle)
        ])

        positions.append(next_position)

    return tuple(positions)


def display_robot(theta1, theta2, theta3, theta4):

    positions = calculate_joint_positions(
        theta1, theta2, theta3, theta4
    )

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    for index in range(4):
        start = positions[index]
        end = positions[index + 1]

        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            [start[2], end[2]],
            linewidth=7,
            marker="o",
            label=f"Link {index + 1}"
        )

    end_effector = positions[-1]

    ax.scatter(
        *end_effector,
        color="red",
        marker="*",
        s=200,
        label="End Effector"
    )

    ax.set_title("Four-Link Robotic Manipulator")
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_zlabel("Z Position (m)")

    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-0.5, 0.5)
    ax.set_zlim(0, 1.5)

    ax.legend()
    ax.grid(True)

    plt.show()

    return end_effector


if __name__ == "__main__":

    print("Four-Link Robotic Manipulator")
    print("--------------------------------")

    positions = calculate_joint_positions(
        JOINT_1_ANGLE,
        JOINT_2_ANGLE,
        JOINT_3_ANGLE,
        JOINT_4_ANGLE
    )

    for index, position in enumerate(positions):
        label = "Base" if index == 0 else f"Joint {index}"
        if index == 4:
            label = "End Effector"

        print(f"{label}: {position}")

    display_robot(
        JOINT_1_ANGLE,
        JOINT_2_ANGLE,
        JOINT_3_ANGLE,
        JOINT_4_ANGLE
    )
    