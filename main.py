"""
PDE4431 Coursework 2
Industrial Manipulator Kinematics Modelling

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Description:
Four-joint PRRR industrial manipulator using Denavit-Hartenberg
parameters, forward kinematics and solid 3D visualisation.

Configuration: PRRR (Prismatic Base, 3 Revolute Joints)

Joint 1: Prismatic - Vertical Lift
Joint 2: Revolute - Base Yaw
Joint 3: Revolute - Shoulder Pitch
Joint 4: Revolute - Elbow Pitch

==============================================================================
                  DENAVIT-HARTENBERG (DH) TABLE
==============================================================================

| Joint | Type                | theta       | d             | a     | alpha |
|:-----:|:--------------------|:------------|:--------------|:------|:------|
|   1   | Prismatic           | 0 deg       | q1 (0-1.2 m)  | 0     | 0 deg |
|   2   | Revolute (Yaw)      | q2          | 0             | 0     | 90 deg|
|   3   | Revolute (Shoulder) | q3          | 0             | 0.5 m | 0 deg |
|   4   | Revolute (Elbow)    | q4          | 0             | 0.4 m | 0 deg |

==============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

# 1. ROBOT CONFIGURATION

# DH link dimensions (metres)
LINK_1_LENGTH = 1.2       # Maximum prismatic travel
LINK_2_LENGTH = 0.0       # Base yaw has no DH link offset
LINK_3_LENGTH = 0.5       # Shoulder link
LINK_4_LENGTH = 0.4       # Elbow link

# Prismatic joint limits
PRISMATIC_MIN = 0.0
PRISMATIC_MAX = 1.2

# Initial joint configuration
PRISMATIC_EXTENSION = 0.6
JOINT_2_ANGLE = 30.0
JOINT_3_ANGLE = 20.0
JOINT_4_ANGLE = -25.0

# Visual configuration
LINK_COLORS = [
    "#888888",   # Vertical lift
    "#1f77b4",   # Base yaw housing
    "#ff7f0e",   # Shoulder link
    "#9467bd"    # Elbow link
]

LINK_RADIUS = 0.035
JOINT_RADIUS = 0.055
TURRET_HEIGHT = 0.10
TURRET_RADIUS = 0.09


# 2. DENAVIT-HARTENBERG TRANSFORMATION

def dh_transform(a, alpha, d, theta):
    """
    Calculate a standard Denavit-Hartenberg
    homogeneous transformation matrix.

    All angular inputs are in radians.
    """

    ct = np.cos(theta)
    st = np.sin(theta)

    ca = np.cos(alpha)
    sa = np.sin(alpha)

    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0, sa, ca, d],
        [0, 0, 0, 1]
    ])


# 3. FORWARD KINEMATICS

def forward_kinematics(q, return_all=False):
    """
    Calculate the configuration of the four-joint PRRR robot.

    q = [d1, theta2, theta3, theta4]

    Joint 1: Prismatic vertical lift
    Joint 2: Revolute base yaw
    Joint 3: Revolute shoulder
    Joint 4: Revolute elbow
    """

    if len(q) != 4:
        raise ValueError("The four-joint robot requires four joint values.")

    d1, t2, t3, t4 = q

    if not PRISMATIC_MIN <= d1 <= PRISMATIC_MAX:
        raise ValueError(
            f"Prismatic extension must be between "
            f"{PRISMATIC_MIN} and {PRISMATIC_MAX} metres."
        )

    # Convert revolute angles from degrees to radians.
    t2, t3, t4 = np.radians([t2, t3, t4])

    # Joint 1: Prismatic vertical lift.
    T01 = dh_transform(
        a=0,
        alpha=0,
        d=d1,
        theta=0
    )

    # Joint 2: Revolute base yaw.
    # DH twist is +90 degrees, as specified in the schematic.
    T12 = dh_transform(
        a=0,
        alpha=np.pi / 2,
        d=0,
        theta=t2
    )

    # Joint 3: Revolute shoulder.
    T23 = dh_transform(
        a=LINK_3_LENGTH,
        alpha=0,
        d=0,
        theta=t3
    )

    # Joint 4: Revolute elbow.
    T34 = dh_transform(
        a=LINK_4_LENGTH,
        alpha=0,
        d=0,
        theta=t4
    )

    # Calculate cumulative transformations.
    T02 = T01 @ T12
    T03 = T02 @ T23
    T04 = T03 @ T34

    if return_all:
        return [
            np.eye(4),
            T01,
            T02,
            T03,
            T04
        ]

    return T04[:3, 3]


def calculate_joint_positions(d1, theta2, theta3, theta4):
    """Return the five coordinate positions of the four-joint robot."""

    frames = forward_kinematics(
        [d1, theta2, theta3, theta4],
        return_all=True
    )

    positions = tuple(
        frame[:3, 3].copy()
        for frame in frames
    )

    return positions


# 4. SOLID LINK VISUALISATION

def draw_link(ax, start, end, color, radius=LINK_RADIUS):
    """Draw an individual solid cylindrical robot link."""

    direction = end - start
    length = np.linalg.norm(direction)

    if length < 1e-9:
        return

    direction = direction / length

    # Select a reference vector that is not parallel
    # to the direction of the link.
    reference = np.array([0.0, 1.0, 0.0])

    if abs(np.dot(direction, reference)) > 0.95:
        reference = np.array([1.0, 0.0, 0.0])

    u = np.cross(direction, reference)
    u = u / np.linalg.norm(u)

    v = np.cross(direction, u)
    v = v / np.linalg.norm(v)

    theta = np.linspace(0, 2 * np.pi, 32)
    distance = np.linspace(0, length, 20)

    Theta, Distance = np.meshgrid(theta, distance)

    X = (
        start[0]
        + Distance * direction[0]
        + radius * np.cos(Theta) * u[0]
        + radius * np.sin(Theta) * v[0]
    )

    Y = (
        start[1]
        + Distance * direction[1]
        + radius * np.cos(Theta) * u[1]
        + radius * np.sin(Theta) * v[1]
    )

    Z = (
        start[2]
        + Distance * direction[2]
        + radius * np.cos(Theta) * u[2]
        + radius * np.sin(Theta) * v[2]
    )

    ax.plot_surface(
        X, Y, Z,
        color=color,
        shade=True,
        linewidth=0,
        antialiased=True
    )


def draw_joint(ax, position, color, radius=JOINT_RADIUS):
    """Draw a rounded spherical joint connection."""

    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 20)

    X = position[0] + radius * np.outer(np.cos(u), np.sin(v))
    Y = position[1] + radius * np.outer(np.sin(u), np.sin(v))
    Z = position[2] + radius * np.outer(
        np.ones_like(u), np.cos(v)
    )

    ax.plot_surface(
        X, Y, Z,
        color=color,
        shade=True,
        linewidth=0,
        antialiased=True
    )


def draw_turret(ax, position):
    """Draw the cylindrical base-yaw housing."""

    lower = position - np.array([0, 0, TURRET_HEIGHT / 2])
    upper = position + np.array([0, 0, TURRET_HEIGHT / 2])

    draw_link(
        ax,
        lower,
        upper,
        LINK_COLORS[1],
        radius=TURRET_RADIUS
    )


# 5. ROBOT VISUALISATION

def display_robot(d1, theta2, theta3, theta4):

    positions = calculate_joint_positions(
        d1, theta2, theta3, theta4
    )

    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")

    # Joint 1: Vertical prismatic column.
    base = np.array([0.0, 0.0, 0.0])

    draw_link(
        ax,
        base,
        positions[1],
        LINK_COLORS[0],
        radius=LINK_RADIUS * 1.5
    )

    # Moving carriage at the top of the lift.
    draw_joint(
        ax,
        positions[1],
        LINK_COLORS[0],
        radius=JOINT_RADIUS * 1.2
    )

    # Joint 2: Base yaw housing.
    draw_turret(ax, positions[2])

    draw_joint(
        ax,
        positions[2],
        LINK_COLORS[1]
    )

    # Joint 3: Shoulder arm.
    draw_link(
        ax,
        positions[2],
        positions[3],
        LINK_COLORS[2]
    )

    draw_joint(
        ax,
        positions[3],
        LINK_COLORS[2]
    )

    # Joint 4: Elbow arm.
    draw_link(
        ax,
        positions[3],
        positions[4],
        LINK_COLORS[3]
    )

    # No separate end-effector or fifth link.

    # Plot formatting.
    ax.set_title("Four-Joint PRRR Industrial Manipulator")

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_zlabel("Z Position (m)")

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_zlim(0, 1.8)

    ax.set_box_aspect((1.5, 1.5, 1.8))

    ax.grid(True)

    plt.tight_layout()
    plt.show()


# 6. MAIN PROGRAM

if __name__ == "__main__":

    print("Four-Joint PRRR Industrial Manipulator")

    q = [
        PRISMATIC_EXTENSION,
        JOINT_2_ANGLE,
        JOINT_3_ANGLE,
        JOINT_4_ANGLE
    ]

    positions = calculate_joint_positions(*q)

    labels = [
        "Robot Base",
        "Prismatic Lift",
        "Base Yaw",
        "Shoulder Joint",
        "Elbow Joint / Final Link Position"
    ]

    for label, position in zip(labels, positions):
        print(f"{label}: {position}")

    print("\nJoint Configuration:")
    print(f"Prismatic extension: {q[0]} m")
    print(f"Base yaw: {q[1]} degrees")
    print(f"Shoulder angle: {q[2]} degrees")
    print(f"Elbow angle: {q[3]} degrees")

    display_robot(*q)