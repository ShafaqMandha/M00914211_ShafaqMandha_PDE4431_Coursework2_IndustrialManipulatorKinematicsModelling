"""
PDE4431 Coursework 2
Industrial Manipulator Kinematics Modelling

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Description:
Four-joint PRRR industrial manipulator using Denavit-Hartenberg
parameters, forward kinematics, solid 3D visualisation and
robot movement animation.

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
from matplotlib.animation import FuncAnimation


# ROBOT CONFIGURATION

# Link lengths (metres)
LINK_1_LENGTH = 1.2
LINK_2_LENGTH = 0.0
LINK_3_LENGTH = 0.5
LINK_4_LENGTH = 0.4

# Prismatic joint limits
PRISMATIC_MIN = 0.0
PRISMATIC_MAX = 1.2

# Initial joint configuration
INITIAL_EXTENSION = 0.6
INITIAL_BASE_ANGLE = 30.0
INITIAL_SHOULDER_ANGLE = 20.0
INITIAL_ELBOW_ANGLE = -25.0

# Visualisation dimensions
LINK_RADIUS = 0.035
JOINT_RADIUS = 0.055
TURRET_HEIGHT = 0.10
TURRET_RADIUS = 0.09

# Pastel colour palette
LINK_COLORS = [
    "#F4A7B9",  # Blush pink - Prismatic lift
    "#CDB4DB",  # Lavender - Base rotation
    "#FFC8A2",  # Peach - Shoulder
    "#A8DADC"   # Pastel blue - Elbow
]

TURRET_COLOR = "#E8C1D5"
JOINT_EDGE_COLOR = "#FFFFFF"


# DENAVIT-HARTENBERG TRANSFORMATION

def dh_transform(a, alpha, d, theta):
    """
    Calculate the standard Denavit-Hartenberg transformation.

    Parameters:
        a: Link length
        alpha: Link twist in radians
        d: Link offset
        theta: Joint angle in radians

    Returns:
        4x4 homogeneous transformation matrix.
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
    ], dtype=float)


# JOINT CONFIGURATION VALIDATION

def validate_joint_configuration(q):
    """
    Validate the four joint variables before calculating
    the robot's forward kinematics.

    Joint variables:
        q[0]: Prismatic extension in metres
        q[1]: Base rotation in degrees
        q[2]: Shoulder rotation in degrees
        q[3]: Elbow rotation in degrees

    Returns:
        Validated NumPy array containing four joint variables.
    """

    try:
        q = np.asarray(q, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            "Joint variables must contain numerical values."
        )

    if q.shape != (4,):
        raise ValueError(
            "The robot requires exactly four joint variables."
        )

    if not np.all(np.isfinite(q)):
        raise ValueError(
            "Joint variables must contain finite values."
        )

    if not PRISMATIC_MIN <= q[0] <= PRISMATIC_MAX:
        raise ValueError(
            f"Prismatic extension must be between "
            f"{PRISMATIC_MIN} and {PRISMATIC_MAX} metres."
        )

    return q


# FORWARD KINEMATICS

def forward_kinematics(q, return_all=False):
    """
    Calculate forward kinematics for the four-joint PRRR robot.

    Joint variables:
        q[0]: Prismatic extension in metres
        q[1]: Base rotation in degrees
        q[2]: Shoulder rotation in degrees
        q[3]: Elbow rotation in degrees

    Returns:
        If return_all is False:
            Final XYZ position.

        If return_all is True:
            Dictionary containing cumulative transformations
            T01, T02, T03 and T04.
    """

    q = validate_joint_configuration(q)

    d1 = q[0]

    theta2 = np.radians(q[1])
    theta3 = np.radians(q[2])
    theta4 = np.radians(q[3])

    # J1: Prismatic vertical lift
    T01 = dh_transform(
        a=0,
        alpha=0,
        d=d1,
        theta=0
    )

    # J2: Revolute base rotation
    T12 = dh_transform(
        a=0,
        alpha=np.pi / 2,
        d=0,
        theta=theta2
    )

    # J3: Revolute shoulder
    T23 = dh_transform(
        a=LINK_3_LENGTH,
        alpha=0,
        d=0,
        theta=theta3
    )

    # J4: Revolute elbow
    T34 = dh_transform(
        a=LINK_4_LENGTH,
        alpha=0,
        d=0,
        theta=theta4
    )

    # Calculate cumulative transformations
    T02 = T01 @ T12
    T03 = T02 @ T23
    T04 = T03 @ T34

    if return_all:
        return {
            "T01": T01,
            "T02": T02,
            "T03": T03,
            "T04": T04
        }

    return T04[:3, 3].copy()


# JOINT POSITION EXTRACTION

def calculate_joint_positions(q):
    """
    Extract the base and four joint positions from the
    cumulative DH transformation matrices.

    Returns:
        List containing five XYZ coordinates:
        robot base, J1, J2, J3 and J4.
    """

    transformations = forward_kinematics(q, return_all=True)

    joint_positions = [
        np.array([0.0, 0.0, 0.0]),
        transformations["T01"][:3, 3].copy(),
        transformations["T02"][:3, 3].copy(),
        transformations["T03"][:3, 3].copy(),
        transformations["T04"][:3, 3].copy()
    ]

    return joint_positions


# 3D LINK VISUALISATION

def draw_link(ax, start, end, color, radius=LINK_RADIUS):
    """
    Draw a solid cylindrical link between two 3D points.
    """

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    if start.shape != (3,) or end.shape != (3,):
        raise ValueError("Link endpoints must be 3D coordinates.")

    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
        raise ValueError("Link endpoints must contain finite values.")

    if radius <= 0:
        raise ValueError("Link radius must be positive.")

    direction = end - start
    length = np.linalg.norm(direction)

    if length < 1e-10:
        return

    direction = direction / length

    reference = np.array([0.0, 0.0, 1.0])

    if abs(np.dot(direction, reference)) > 0.99:
        reference = np.array([1.0, 0.0, 0.0])

    vector1 = np.cross(direction, reference)
    vector1 = vector1 / np.linalg.norm(vector1)

    vector2 = np.cross(direction, vector1)

    angle = np.linspace(0, 2 * np.pi, 30)
    distance = np.linspace(0, length, 10)

    angle_grid, distance_grid = np.meshgrid(angle, distance)

    x = (
        start[0]
        + direction[0] * distance_grid
        + radius * (
            vector1[0] * np.cos(angle_grid)
            + vector2[0] * np.sin(angle_grid)
        )
    )

    y = (
        start[1]
        + direction[1] * distance_grid
        + radius * (
            vector1[1] * np.cos(angle_grid)
            + vector2[1] * np.sin(angle_grid)
        )
    )

    z = (
        start[2]
        + direction[2] * distance_grid
        + radius * (
            vector1[2] * np.cos(angle_grid)
            + vector2[2] * np.sin(angle_grid)
        )
    )

    ax.plot_surface(
        x, y, z,
        color=color,
        edgecolor="none",
        shade=True
    )


def draw_joint(ax, position, color, radius=JOINT_RADIUS):
    """
    Draw a spherical robot joint using the pastel colour palette.
    """

    position = np.asarray(position, dtype=float)

    u = np.linspace(0, 2 * np.pi, 20)
    v = np.linspace(0, np.pi, 20)

    x = position[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = position[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = position[2] + radius * np.outer(np.ones_like(u), np.cos(v))

    ax.plot_surface(
        x, y, z,
        color=color,
        edgecolor="none",
        shade=True
    )


def draw_turret(ax, position):
    """
    Draw the pastel cylindrical base turret of the manipulator.
    """

    position = np.asarray(position, dtype=float)

    theta = np.linspace(0, 2 * np.pi, 30)
    z = np.linspace(
        position[2] - TURRET_HEIGHT / 2,
        position[2] + TURRET_HEIGHT / 2,
        2
    )

    theta_grid, z_grid = np.meshgrid(theta, z)

    x = position[0] + TURRET_RADIUS * np.cos(theta_grid)
    y = position[1] + TURRET_RADIUS * np.sin(theta_grid)

    ax.plot_surface(
        x, y, z_grid,
        color=TURRET_COLOR,
        edgecolor="none",
        shade=True
    )


# DISPLAY ROBOT

def display_robot(q):
    """
    Display the four-joint PRRR manipulator using solid
    cylindrical links and spherical joints.
    """

    positions = calculate_joint_positions(q)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    base = positions[0]
    prismatic_joint = positions[1]
    base_joint = positions[2]
    shoulder_joint = positions[3]
    elbow_joint = positions[4]

    # Vertical prismatic lift
    draw_link(
        ax,
        base,
        prismatic_joint,
        LINK_COLORS[0],
        radius=LINK_RADIUS
    )

    # Base turret
    draw_turret(ax, base_joint)

    # Shoulder link
    draw_link(
        ax,
        base_joint,
        shoulder_joint,
        LINK_COLORS[2]
    )

    # Elbow link
    draw_link(
        ax,
        shoulder_joint,
        elbow_joint,
        LINK_COLORS[3]
    )

    # Joint spheres
    draw_joint(ax, prismatic_joint, LINK_COLORS[0])
    draw_joint(ax, base_joint, LINK_COLORS[1])
    draw_joint(ax, shoulder_joint, LINK_COLORS[2])
    draw_joint(ax, elbow_joint, LINK_COLORS[3])

    # Coordinate labels
    ax.text(*base, " Base", color="#555555")
    ax.text(*prismatic_joint, " J1", color="#555555")
    ax.text(*base_joint, " J2", color="#555555")
    ax.text(*shoulder_joint, " J3", color="#555555")
    ax.text(*elbow_joint, " J4", color="#555555")

    # Plot configuration
    ax.set_title(
        "Four-Joint PRRR Industrial Manipulator",
        fontsize=14,
        pad=20,
        color="#8D6278"
    )

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_zlabel("Z Position (m)")

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_zlim(0, 1.8)

    ax.set_box_aspect((1, 1, 1))
    ax.grid(True)

    plt.tight_layout()
    plt.show()


# ROBOT MOVEMENT ANIMATION - COMMIT 11

def animate_robot():
    """
    Animate the four-joint PRRR industrial manipulator.

    The solid cylindrical links, base turret and spherical
    joints are redrawn at every animation frame.

    Returns:
        Matplotlib FuncAnimation object.
    """

    # Starting joint configuration
    start_config = np.array([
        INITIAL_EXTENSION,
        INITIAL_BASE_ANGLE,
        INITIAL_SHOULDER_ANGLE,
        INITIAL_ELBOW_ANGLE
    ])

    # Target joint configuration
    end_config = np.array([
        1.0,
        60.0,
        35.0,
        -50.0
    ])

    # Validate both configurations
    start_config = validate_joint_configuration(start_config)
    end_config = validate_joint_configuration(end_config)

    # Create animation figure
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    def update(frame):
        """
        Redraw the complete solid robot for each frame.
        """

        ax.clear()

        # Interpolate joint configuration
        q = start_config + frame * (
            end_config - start_config
        )

        # Calculate joint positions
        positions = calculate_joint_positions(q)

        base = positions[0]
        prismatic_joint = positions[1]
        base_joint = positions[2]
        shoulder_joint = positions[3]
        elbow_joint = positions[4]

        # Vertical prismatic link
        draw_link(
            ax,
            base,
            prismatic_joint,
            LINK_COLORS[0]
        )

        # Base turret
        draw_turret(ax, base_joint)

        # Shoulder link
        draw_link(
            ax,
            base_joint,
            shoulder_joint,
            LINK_COLORS[2]
        )

        # Elbow link
        draw_link(
            ax,
            shoulder_joint,
            elbow_joint,
            LINK_COLORS[3]
        )

        # Joint spheres
        draw_joint(ax, prismatic_joint, LINK_COLORS[0])
        draw_joint(ax, base_joint, LINK_COLORS[1])
        draw_joint(ax, shoulder_joint, LINK_COLORS[2])
        draw_joint(ax, elbow_joint, LINK_COLORS[3])

        # Joint labels
        ax.text(*base, " Base", color="#555555")
        ax.text(*prismatic_joint, " J1", color="#555555")
        ax.text(*base_joint, " J2", color="#555555")
        ax.text(*shoulder_joint, " J3", color="#555555")
        ax.text(*elbow_joint, " J4", color="#555555")

        # Preserve original graph dimensions
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_zlim(0, 1.8)

        ax.set_box_aspect((1, 1, 1))
        ax.grid(True)

        ax.set_xlabel("X Position (m)")
        ax.set_ylabel("Y Position (m)")
        ax.set_zlabel("Z Position (m)")

        ax.set_title(
            "Four-Joint PRRR Industrial Manipulator\n"
            f"Lift: {q[0]:.2f} m | "
            f"Base: {q[1]:.1f} deg | "
            f"Shoulder: {q[2]:.1f} deg | "
            f"Elbow: {q[3]:.1f} deg",
            fontsize=11,
            pad=15,
            color="#8D6278"
        )

    # Generate animation
    robot_animation = FuncAnimation(
        fig,
        update,
        frames=np.linspace(0.0, 1.0, 60),
        interval=80,
        blit=False,
        repeat=True,
        cache_frame_data=False
    )

    return robot_animation


# MAIN PROGRAM

if __name__ == "__main__":

    joint_values = [
        INITIAL_EXTENSION,
        INITIAL_BASE_ANGLE,
        INITIAL_SHOULDER_ANGLE,
        INITIAL_ELBOW_ANGLE
    ]

    print("\nINDUSTRIAL MANIPULATOR - FORWARD KINEMATICS")
    print("=" * 50)

    print(f"Prismatic extension: {joint_values[0]:.3f} m")
    print(f"Base rotation:       {joint_values[1]:.2f} degrees")
    print(f"Shoulder rotation:   {joint_values[2]:.2f} degrees")
    print(f"Elbow rotation:      {joint_values[3]:.2f} degrees")

    joint_positions = calculate_joint_positions(joint_values)

    print("\nJOINT POSITIONS")
    print("=" * 50)

    joint_names = [
        "Robot Base",
        "Joint 1 - Prismatic",
        "Joint 2 - Base",
        "Joint 3 - Shoulder",
        "Joint 4 - Elbow"
    ]

    for name, position in zip(joint_names, joint_positions):
        print(
            f"{name}: "
            f"X={position[0]:.4f}, "
            f"Y={position[1]:.4f}, "
            f"Z={position[2]:.4f}"
        )

    print("\nFinal end position:")
    print(forward_kinematics(joint_values))

    # Start robot movement animation
    robot_animation = animate_robot()

    plt.show()
