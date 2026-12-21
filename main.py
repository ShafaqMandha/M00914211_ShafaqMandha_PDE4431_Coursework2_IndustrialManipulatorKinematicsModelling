"""
PDE4431 Coursework 2
Industrial Manipulator Kinematics Modelling

Name: Shafaq Mandha
MISIS: M00914211

Initial two-link robotic manipulator.
"""

import numpy as np
import matplotlib.pyplot as plt


# ==========================================
# ROBOT PARAMETERS
# ==========================================

LINK_1_LENGTH = 0.5  # metres
LINK_2_LENGTH = 0.4  # metres

JOINT_1_ANGLE = 45   # degrees
JOINT_2_ANGLE = 30   # degrees


# ==========================================
# FORWARD KINEMATICS
# ==========================================

def calculate_joint_positions(theta1, theta2):
    """
    Calculate the coordinates of the robot joints
    using two-link forward kinematics.

    The robot moves in the X-Z plane.
    """

    # Convert degrees to radians
    theta1 = np.radians(theta1)
    theta2 = np.radians(theta2)

    # Base position
    base = np.array([0.0, 0.0, 0.0])

    # First joint position
    joint_1 = np.array([
        LINK_1_LENGTH * np.cos(theta1),
        0.0,
        LINK_1_LENGTH * np.sin(theta1)
    ])

    # End-effector position
    joint_2 = np.array([
        LINK_1_LENGTH * np.cos(theta1)
        + LINK_2_LENGTH * np.cos(theta1 + theta2),

        0.0,

        LINK_1_LENGTH * np.sin(theta1)
        + LINK_2_LENGTH * np.sin(theta1 + theta2)
    ])

    return base, joint_1, joint_2


# ==========================================
# 3D ROBOT VISUALISATION
# ==========================================

def display_robot(theta1, theta2):

    base, joint_1, end_effector = calculate_joint_positions(
        theta1, theta2
    )

    # Create 3D figure
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Draw robot links
    ax.plot(
        [base[0], joint_1[0]],
        [base[1], joint_1[1]],
        [base[2], joint_1[2]],
        linewidth=7,
        marker="o",
        markersize=10,
        label="Link 1"
    )

    ax.plot(
        [joint_1[0], end_effector[0]],
        [joint_1[1], end_effector[1]],
        [joint_1[2], end_effector[2]],
        linewidth=7,
        marker="o",
        markersize=10,
        label="Link 2"
    )

    # Highlight the end effector
    ax.scatter(
        end_effector[0],
        end_effector[1],
        end_effector[2],
        s=120,
        marker="*",
        label="End Effector"
    )

    # Draw ground reference
    ax.plot(
        [-0.2, 1.0],
        [0, 0],
        [0, 0],
        linestyle="--",
        label="Ground Reference"
    )

    # Configure axes
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_zlabel("Z Position (m)")

    ax.set_title("Two-Link Robotic Manipulator")

    ax.set_xlim(-0.2, 1.0)
    ax.set_ylim(-0.5, 0.5)
    ax.set_zlim(0, 1.0)

    ax.set_box_aspect((1.2, 1, 1))
    ax.legend()
    ax.grid(True)

    plt.show()

    return end_effector


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    print("TWO-LINK ROBOTIC MANIPULATOR")
    print("----------------------------")

    print(f"Link 1 length: {LINK_1_LENGTH} m")
    print(f"Link 2 length: {LINK_2_LENGTH} m")

    print(f"Joint 1 angle: {JOINT_1_ANGLE} degrees")
    print(f"Joint 2 angle: {JOINT_2_ANGLE} degrees")

    base, joint_1, end_effector = calculate_joint_positions(
        JOINT_1_ANGLE,
        JOINT_2_ANGLE
    )

    print("\nJoint Coordinates:")
    print(f"Base: {base}")
    print(f"Joint 1: {joint_1}")
    print(f"End Effector: {end_effector}")

    display_robot(JOINT_1_ANGLE, JOINT_2_ANGLE)
