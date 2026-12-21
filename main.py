"""
PDE4431 Coursework 2
Industrial Manipulator Kinematics Modelling

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Description:
Four-joint PRRR industrial manipulator using Denavit-Hartenberg
parameters, forward kinematics, inverse kinematics, joint-space
trajectory planning, workspace analysis and solid 3D visualisation.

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


# ==============================================================================
# ROBOT CONFIGURATION
# ==============================================================================

LINK_1_LENGTH = 1.2
LINK_2_LENGTH = 0.0
LINK_3_LENGTH = 0.5
LINK_4_LENGTH = 0.4

PRISMATIC_MIN = 0.0
PRISMATIC_MAX = 1.2

BASE_MIN = -180.0
BASE_MAX = 180.0

SHOULDER_MIN = -90.0
SHOULDER_MAX = 90.0

ELBOW_MIN = -135.0
ELBOW_MAX = 135.0

JOINT_LIMITS = {
    2: (BASE_MIN, BASE_MAX),
    3: (SHOULDER_MIN, SHOULDER_MAX),
    4: (ELBOW_MIN, ELBOW_MAX)
}

INITIAL_EXTENSION = 0.6
INITIAL_BASE_ANGLE = 30.0
INITIAL_SHOULDER_ANGLE = 20.0
INITIAL_ELBOW_ANGLE = -25.0

LINK_RADIUS = 0.035
JOINT_RADIUS = 0.055
TURRET_HEIGHT = 0.10
TURRET_RADIUS = 0.09

# Pastel colour palette
LINK_COLORS = [
    "#F4A7B9",  # Blush pink
    "#CDB4DB",  # Lavender
    "#FFC8A2",  # Peach
    "#A8DADC"   # Pastel blue
]

TURRET_COLOR = "#E8C1D5"


# ==============================================================================
# WORKSPACE CONFIGURATION
# ==============================================================================

WORKSPACE_SAMPLES = 20000
WORKSPACE_RANDOM_SEED = 42
WORKSPACE_COLOR = "#CDB4DB"
WORKSPACE_POINT_SIZE = 2


# ==============================================================================
# DENAVIT-HARTENBERG TRANSFORMATION
# ==============================================================================

def dh_transform(a, alpha, d, theta):
    """Calculate the standard DH homogeneous transformation."""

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


# ==============================================================================
# JOINT CONFIGURATION VALIDATION
# ==============================================================================

def validate_joint_configuration(q):
    """Validate the four joint variables and their limits."""

    try:
        q = np.asarray(q, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Joint variables must be numerical.")

    if q.shape != (4,):
        raise ValueError("Exactly four joint variables are required.")

    if not np.all(np.isfinite(q)):
        raise ValueError("Joint variables must be finite.")

    if not PRISMATIC_MIN <= q[0] <= PRISMATIC_MAX:
        raise ValueError(
            f"Prismatic extension must be between "
            f"{PRISMATIC_MIN} and {PRISMATIC_MAX} metres."
        )

    for joint_number, (minimum, maximum) in JOINT_LIMITS.items():
        angle = q[joint_number - 1]

        if not minimum <= angle <= maximum:
            raise ValueError(
                f"Joint {joint_number} angle must be between "
                f"{minimum} and {maximum} degrees."
            )

    return q


# ==============================================================================
# FORWARD KINEMATICS
# ==============================================================================

def forward_kinematics(q, return_all=False):
    """Calculate the end position or cumulative DH transformations."""

    q = validate_joint_configuration(q)

    T01 = dh_transform(0, 0, q[0], 0)

    T12 = dh_transform(
        0, np.pi / 2, 0, np.radians(q[1])
    )

    T23 = dh_transform(
        LINK_3_LENGTH, 0, 0, np.radians(q[2])
    )

    T34 = dh_transform(
        LINK_4_LENGTH, 0, 0, np.radians(q[3])
    )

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


# ==============================================================================
# INVERSE KINEMATICS
# ==============================================================================

def inverse_kinematics(target, q4=INITIAL_ELBOW_ANGLE):
    """Calculate a valid joint configuration for an XYZ target."""

    try:
        target = np.asarray(target, dtype=float)
        q4 = float(q4)
    except (TypeError, ValueError):
        raise ValueError("Target and elbow angle must be numerical.")

    if target.shape != (3,):
        raise ValueError("Target must contain exactly three coordinates.")

    if not np.all(np.isfinite(target)) or not np.isfinite(q4):
        raise ValueError("Target and elbow angle must be finite.")

    if not ELBOW_MIN <= q4 <= ELBOW_MAX:
        raise ValueError("Elbow angle is outside its joint limits.")

    x, y, z = target

    radial_distance = np.sqrt(x ** 2 + y ** 2)
    theta2 = np.degrees(np.arctan2(y, x))

    if radial_distance > LINK_3_LENGTH + LINK_4_LENGTH + 1e-9:
        raise ValueError("Target is outside the reachable workspace.")

    elbow = np.radians(q4)
    best_candidate = None
    best_error = np.inf

    for theta3 in np.linspace(SHOULDER_MIN, SHOULDER_MAX, 1801):
        theta3_radians = np.radians(theta3)

        planar_radial = (
            LINK_3_LENGTH * np.cos(theta3_radians)
            + LINK_4_LENGTH * np.cos(theta3_radians + elbow)
        )

        planar_height = (
            LINK_3_LENGTH * np.sin(theta3_radians)
            + LINK_4_LENGTH * np.sin(theta3_radians + elbow)
        )

        q1 = z - planar_height
        candidate = np.array([q1, theta2, theta3, q4])

        try:
            candidate = validate_joint_configuration(candidate)
        except ValueError:
            continue

        calculated = forward_kinematics(candidate)

        radial_error = abs(
            np.hypot(calculated[0], calculated[1]) - radial_distance
        )

        error = radial_error + abs(calculated[2] - z)

        if error < best_error:
            best_error = error
            best_candidate = candidate

        if np.allclose(calculated, target, atol=1e-7):
            return candidate

    if best_candidate is not None and radial_distance <= (
        LINK_3_LENGTH + LINK_4_LENGTH
    ):
        return best_candidate

    raise ValueError(
        "Target cannot be reached within the joint limits."
    )


# ==============================================================================
# JOINT POSITION EXTRACTION
# ==============================================================================

def calculate_joint_positions(q):
    """Return the base and four joint XYZ positions."""

    transformations = forward_kinematics(q, return_all=True)

    return [
        np.array([0.0, 0.0, 0.0]),
        transformations["T01"][:3, 3].copy(),
        transformations["T02"][:3, 3].copy(),
        transformations["T03"][:3, 3].copy(),
        transformations["T04"][:3, 3].copy()
    ]


# ==============================================================================
# TRAJECTORY PLANNING
# ==============================================================================

def smoothstep(t):
    """
    Calculate cubic smoothstep interpolation.

    The result starts at 0 and finishes at 1, with zero
    velocity at both endpoints.
    """

    if not 0.0 <= t <= 1.0:
        raise ValueError("Interpolation value must be between 0 and 1.")

    return 3 * t ** 2 - 2 * t ** 3


def plan_joint_trajectory(start, end, num_points=100):
    """
    Generate a smooth trajectory between two joint configurations.

    Returns:
        NumPy array with shape (num_points, 4).
    """

    start = validate_joint_configuration(start)
    end = validate_joint_configuration(end)

    if isinstance(num_points, bool) or not isinstance(
        num_points, (int, np.integer)
    ):
        raise ValueError("Number of trajectory points must be an integer.")

    if num_points < 2:
        raise ValueError("At least two trajectory points are required.")

    time_values = np.linspace(0.0, 1.0, num_points)

    trajectory = []

    for t in time_values:
        progress = smoothstep(float(t))
        configuration = start + progress * (end - start)
        trajectory.append(configuration)

    return np.asarray(trajectory, dtype=float)


# ==============================================================================
# WORKSPACE ANALYSIS
# ==============================================================================

def calculate_workspace(
    num_samples=WORKSPACE_SAMPLES,
    seed=WORKSPACE_RANDOM_SEED
):
    """
    Calculate the reachable workspace using sampled joint configurations.

    Random configurations are generated within the four joint limits.
    Forward kinematics converts each configuration into an XYZ position.

    Returns:
        NumPy array with shape (num_samples, 3).
    """

    if isinstance(num_samples, bool) or not isinstance(
        num_samples, (int, np.integer)
    ):
        raise ValueError("Number of workspace samples must be an integer.")

    if num_samples < 1:
        raise ValueError("At least one workspace sample is required.")

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("Random seed must be an integer.")

    rng = np.random.default_rng(seed)

    prismatic_values = rng.uniform(
        PRISMATIC_MIN, PRISMATIC_MAX, num_samples
    )

    base_values = rng.uniform(
        BASE_MIN, BASE_MAX, num_samples
    )

    shoulder_values = rng.uniform(
        SHOULDER_MIN, SHOULDER_MAX, num_samples
    )

    elbow_values = rng.uniform(
        ELBOW_MIN, ELBOW_MAX, num_samples
    )

    workspace_points = []

    for i in range(num_samples):

        configuration = [
            prismatic_values[i],
            base_values[i],
            shoulder_values[i],
            elbow_values[i]
        ]

        position = forward_kinematics(configuration)

        workspace_points.append(position)

    return np.asarray(workspace_points, dtype=float)


def analyse_workspace(workspace_points):
    """
    Calculate the minimum and maximum reachable XYZ coordinates.

    Returns:
        Dictionary containing workspace boundaries and radial reach.
    """

    workspace_points = np.asarray(workspace_points, dtype=float)

    if workspace_points.ndim != 2 or workspace_points.shape[1] != 3:
        raise ValueError("Workspace points must have shape (n, 3).")

    if len(workspace_points) == 0:
        raise ValueError("Workspace data cannot be empty.")

    if not np.all(np.isfinite(workspace_points)):
        raise ValueError("Workspace positions must be finite.")

    minimum = np.min(workspace_points, axis=0)
    maximum = np.max(workspace_points, axis=0)

    radial_distances = np.sqrt(
        workspace_points[:, 0] ** 2
        + workspace_points[:, 1] ** 2
    )

    return {
        "minimum": minimum,
        "maximum": maximum,
        "x_range": (minimum[0], maximum[0]),
        "y_range": (minimum[1], maximum[1]),
        "z_range": (minimum[2], maximum[2]),
        "maximum_radial_reach": np.max(radial_distances),
        "sample_count": len(workspace_points)
    }


def print_workspace_report(workspace_points):
    """Print the calculated workspace boundaries."""

    report = analyse_workspace(workspace_points)

    print("\nWORKSPACE ANALYSIS")
    print("=" * 50)

    print("Number of sampled positions:", report["sample_count"])

    print("\nReachable coordinate ranges:")

    print(
        f"X: {report['x_range'][0]:.3f} m "
        f"to {report['x_range'][1]:.3f} m"
    )

    print(
        f"Y: {report['y_range'][0]:.3f} m "
        f"to {report['y_range'][1]:.3f} m"
    )

    print(
        f"Z: {report['z_range'][0]:.3f} m "
        f"to {report['z_range'][1]:.3f} m"
    )

    print(
        "Maximum radial reach:",
        f"{report['maximum_radial_reach']:.3f} m"
    )

    print("\nWorkspace calculation completed successfully.")
    print("=" * 50)


def display_workspace(workspace_points):
    """
    Display the calculated reachable workspace in 3D.

    Each point represents an end-effector position produced
    by a valid joint configuration.
    """

    workspace_points = np.asarray(workspace_points, dtype=float)

    report = analyse_workspace(workspace_points)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        workspace_points[:, 0],
        workspace_points[:, 1],
        workspace_points[:, 2],
        color=WORKSPACE_COLOR,
        s=WORKSPACE_POINT_SIZE,
        alpha=0.18,
        label="Reachable positions"
    )

    ax.scatter(
        [0], [0], [0],
        color="#F4A7B9",
        s=65,
        marker="o",
        label="Robot base"
    )

    ax.set_title(
        "PRRR Industrial Manipulator - Reachable Workspace",
        fontsize=13,
        color="#8D6278",
        pad=18
    )

    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_zlabel("Z Position (m)")

    padding = 0.1

    ax.set_xlim(
        report["x_range"][0] - padding,
        report["x_range"][1] + padding
    )

    ax.set_ylim(
        report["y_range"][0] - padding,
        report["y_range"][1] + padding
    )

    ax.set_zlim(
        min(0, report["z_range"][0] - padding),
        report["z_range"][1] + padding
    )

    ax.set_box_aspect((1, 1, 1))
    ax.grid(True)
    ax.legend()

    plt.tight_layout()
    plt.show()


# ==============================================================================
# 3D LINK VISUALISATION
# ==============================================================================

def draw_link(ax, start, end, color, radius=LINK_RADIUS):
    """Draw a solid cylindrical link between two 3D points."""

    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)

    if start.shape != (3,) or end.shape != (3,):
        raise ValueError("Link endpoints must be 3D coordinates.")

    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(end)):
        raise ValueError("Link endpoints must be finite.")

    if radius <= 0:
        raise ValueError("Link radius must be positive.")

    direction = end - start
    length = np.linalg.norm(direction)

    if length < 1e-10:
        return

    direction /= length

    reference = np.array([0.0, 0.0, 1.0])

    if abs(np.dot(direction, reference)) > 0.99:
        reference = np.array([1.0, 0.0, 0.0])

    vector1 = np.cross(direction, reference)
    vector1 /= np.linalg.norm(vector1)

    vector2 = np.cross(direction, vector1)

    angle = np.linspace(0, 2 * np.pi, 30)
    distance = np.linspace(0, length, 10)

    angle_grid, distance_grid = np.meshgrid(angle, distance)

    x = (
        start[0] + direction[0] * distance_grid
        + radius * (
            vector1[0] * np.cos(angle_grid)
            + vector2[0] * np.sin(angle_grid)
        )
    )

    y = (
        start[1] + direction[1] * distance_grid
        + radius * (
            vector1[1] * np.cos(angle_grid)
            + vector2[1] * np.sin(angle_grid)
        )
    )

    z = (
        start[2] + direction[2] * distance_grid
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
    """Draw a spherical robot joint."""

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
    """Draw the cylindrical base turret."""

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


# ==============================================================================
# ROBOT DISPLAY
# ==============================================================================

def draw_robot_on_axes(ax, q, title="Four-Joint PRRR Industrial Manipulator"):
    """Draw the complete robot on an existing 3D axes."""

    positions = calculate_joint_positions(q)

    base, joint_1, joint_2, joint_3, joint_4 = positions

    # Vertical prismatic lift
    draw_link(ax, base, joint_1, LINK_COLORS[0])

    # Base turret
    draw_turret(ax, joint_2)

    # Shoulder link
    draw_link(ax, joint_2, joint_3, LINK_COLORS[2])

    # Elbow link
    draw_link(ax, joint_3, joint_4, LINK_COLORS[3])

    # All four joint markers
    draw_joint(ax, joint_1, LINK_COLORS[0])
    draw_joint(ax, joint_2, LINK_COLORS[1])
    draw_joint(ax, joint_3, LINK_COLORS[2])
    draw_joint(ax, joint_4, LINK_COLORS[3])

    # Joint labels
    ax.text(*base, " Base", color="#555555")
    ax.text(*joint_1, " J1", color="#555555")
    ax.text(*joint_2, " J2", color="#555555")
    ax.text(*joint_3, " J3", color="#555555")
    ax.text(*joint_4, " J4", color="#555555")

    # Preserve the original graph dimensions
    ax.set_title(title, fontsize=13, pad=18, color="#8D6278")
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_zlabel("Z Position (m)")

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_zlim(0, 1.8)

    ax.set_box_aspect((1, 1, 1))
    ax.grid(True)


def display_robot(q):
    """Display the robot in its supplied joint configuration."""

    q = validate_joint_configuration(q)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    draw_robot_on_axes(ax, q)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# ROBOT MOVEMENT ANIMATION
# ==============================================================================

def animate_robot(start=None, end=None, num_points=60):
    """Animate the robot following a smooth joint-space trajectory."""

    if start is None:
        start = [
            INITIAL_EXTENSION,
            INITIAL_BASE_ANGLE,
            INITIAL_SHOULDER_ANGLE,
            INITIAL_ELBOW_ANGLE
        ]

    if end is None:
        end = [1.0, 60.0, 35.0, -50.0]

    trajectory = plan_joint_trajectory(
        start,
        end,
        num_points=num_points
    )

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    def update(frame):
        ax.clear()

        q = trajectory[frame]

        title = (
            "Smooth Robot Trajectory\n"
            f"Lift: {q[0]:.2f} m | "
            f"Base: {q[1]:.1f} deg | "
            f"Shoulder: {q[2]:.1f} deg | "
            f"Elbow: {q[3]:.1f} deg"
        )

        draw_robot_on_axes(ax, q, title)

    animation = FuncAnimation(
        fig,
        update,
        frames=len(trajectory),
        interval=80,
        blit=False,
        repeat=True,
        cache_frame_data=False
    )

    return animation


# ==============================================================================
# MAIN PROGRAM
# ==============================================================================

if __name__ == "__main__":

    initial_configuration = [
        INITIAL_EXTENSION,
        INITIAL_BASE_ANGLE,
        INITIAL_SHOULDER_ANGLE,
        INITIAL_ELBOW_ANGLE
    ]

    final_configuration = [
        1.0,
        60.0,
        35.0,
        -50.0
    ]

    print("\nINDUSTRIAL MANIPULATOR - KINEMATICS")
    print("=" * 50)

    print("\nINITIAL JOINT CONFIGURATION")

    joint_names = [
        "Prismatic extension",
        "Base rotation",
        "Shoulder rotation",
        "Elbow rotation"
    ]

    for name, value in zip(joint_names, initial_configuration):
        print(f"{name}: {value}")

    # Forward kinematics
    print("\nFORWARD KINEMATICS")
    print("=" * 50)

    initial_position = forward_kinematics(initial_configuration)

    print("Initial end position:", initial_position)

    # Inverse kinematics
    print("\nINVERSE KINEMATICS")
    print("=" * 50)

    calculated_configuration = inverse_kinematics(
        initial_position,
        q4=INITIAL_ELBOW_ANGLE
    )

    print("Calculated joint configuration:")
    print(calculated_configuration)

    # Trajectory planning
    print("\nTRAJECTORY PLANNING")
    print("=" * 50)

    trajectory = plan_joint_trajectory(
        initial_configuration,
        final_configuration,
        num_points=60
    )

    print("Trajectory generated successfully.")
    print("Number of trajectory points:", len(trajectory))
    print("Starting configuration:", trajectory[0])
    print("Ending configuration:", trajectory[-1])

    # Workspace analysis
    workspace_points = calculate_workspace(
        num_samples=WORKSPACE_SAMPLES
    )

    print_workspace_report(workspace_points)

    # Display reachable workspace
    display_workspace(workspace_points)

    # Animate the planned trajectory
    robot_animation = animate_robot(
        initial_configuration,
        final_configuration,
        num_points=60
    )

    plt.show()
