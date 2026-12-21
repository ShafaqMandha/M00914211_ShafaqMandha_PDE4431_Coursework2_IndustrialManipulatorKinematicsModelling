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
trajectory planning and solid 3D visualisation.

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
from matplotlib.widgets import CheckButtons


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

LINK_COLORS = [
    "#F4A7B9",
    "#CDB4DB",
    "#FFC8A2",
    "#A8DADC"
]

TURRET_COLOR = "#E8C1D5"

BACKGROUND_COLOR = "#FFF9FC"
TEXT_COLOR = "#665363"
ACCENT_COLOR = "#B889A8"
ENVELOPE_COLOR = "#BFA4D5"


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
# JOINT LIMIT CHECKING AND CONFIGURATION VALIDATION
# ==============================================================================

def check_joint_limits(q):
    """
    Check whether all four joints are within their permitted limits.

    Returns True when the configuration is valid.
    Raises ValueError when any joint exceeds its limits.
    """

    try:
        q = np.asarray(q, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Joint variables must be numerical.")

    if q.shape != (4,):
        raise ValueError("Exactly four joint variables are required.")

    if not np.all(np.isfinite(q)):
        raise ValueError("Joint variables must be finite.")

    # J1: Prismatic vertical lift
    if not PRISMATIC_MIN <= q[0] <= PRISMATIC_MAX:
        raise ValueError(
            f"J1 Prismatic extension must be between "
            f"{PRISMATIC_MIN} and {PRISMATIC_MAX} metres."
        )

    # J2, J3 and J4: Revolute joints
    for joint_number, (minimum, maximum) in JOINT_LIMITS.items():
        angle = q[joint_number - 1]

        if not minimum <= angle <= maximum:
            raise ValueError(
                f"J{joint_number} angle must be between "
                f"{minimum} and {maximum} degrees."
            )

    return True


def validate_joint_configuration(q):
    """
    Validate a robot configuration and return its numerical values.
    """

    check_joint_limits(q)

    return np.asarray(q, dtype=float)


# ==============================================================================
# FORWARD KINEMATICS
# ==============================================================================

def forward_kinematics(q, return_all=False):
    """Calculate the end-effector position or all DH transformations."""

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

        planar_height = (
            LINK_3_LENGTH * np.sin(theta3_radians)
            + LINK_4_LENGTH * np.sin(theta3_radians + elbow)
        )

        q1 = z - planar_height

        candidate = np.array([
            q1,
            theta2,
            theta3,
            q4
        ])

        try:
            candidate = validate_joint_configuration(candidate)
        except ValueError:
            continue

        calculated = forward_kinematics(candidate)
        error = np.linalg.norm(calculated - target)

        if error < best_error:
            best_error = error
            best_candidate = candidate

        if np.allclose(calculated, target, atol=1e-7):
            return candidate

    if best_candidate is not None and radial_distance <= (
        LINK_3_LENGTH + LINK_4_LENGTH
    ):
        return best_candidate

    raise ValueError("Target cannot be reached within the joint limits.")


# ==============================================================================
# JOINT POSITION EXTRACTION
# ==============================================================================

def calculate_joint_positions(q):
    """Return the XYZ positions of the base and four robot joints."""

    transformations = forward_kinematics(q, return_all=True)

    return [
        np.array([0.0, 0.0, 0.0]),
        transformations["T01"][:3, 3].copy(),
        transformations["T02"][:3, 3].copy(),
        transformations["T03"][:3, 3].copy(),
        transformations["T04"][:3, 3].copy()
    ]


# ==============================================================================
# QUINTIC TRAJECTORY INTERPOLATION & TRAJECTORY PLANNING
# ==============================================================================

def smoothstep(t):
    """
    Calculate quintic smoothstep interpolation.

    Provides zero velocity and acceleration at both endpoints.
    """

    try:
        t = float(t)
    except (TypeError, ValueError):
        raise ValueError("Interpolation value must be numerical.")

    if not np.isfinite(t):
        raise ValueError("Interpolation value must be finite.")

    if not 0.0 <= t <= 1.0:
        raise ValueError("Interpolation value must be between 0 and 1.")

    return 10 * t**3 - 15 * t**4 + 6 * t**5


def plan_joint_trajectory(start, end, num_points=100):
    """Generate a smooth joint-space trajectory."""

    start = validate_joint_configuration(start)
    end = validate_joint_configuration(end)

    if isinstance(num_points, bool) or not isinstance(
        num_points, (int, np.integer)
    ):
        raise ValueError("Number of trajectory points must be an integer.")

    if num_points < 2:
        raise ValueError("At least two trajectory points are required.")

    normalized_time = np.linspace(0.0, 1.0, num_points)
    time_values = (
        0.5
        - 0.5 * np.cos(np.pi * normalized_time)
    )

    trajectory = []

    for t in time_values:
        progress = smoothstep(float(t))
        trajectory.append(start + progress * (end - start))

    return np.asarray(trajectory, dtype=float)


# ==============================================================================
# WORKSPACE ANALYSIS
# ==============================================================================

def calculate_workspace(num_samples, seed=None):
    """Generate random valid configurations and calculate XYZ positions."""

    if isinstance(num_samples, bool) or not isinstance(
        num_samples, (int, np.integer)
    ):
        raise ValueError("Number of workspace samples must be an integer.")

    if num_samples <= 0:
        raise ValueError("Number of workspace samples must be positive.")

    rng = np.random.default_rng(seed)
    points = []

    for _ in range(num_samples):

        configuration = np.array([
            rng.uniform(PRISMATIC_MIN, PRISMATIC_MAX),
            rng.uniform(BASE_MIN, BASE_MAX),
            rng.uniform(SHOULDER_MIN, SHOULDER_MAX),
            rng.uniform(ELBOW_MIN, ELBOW_MAX)
        ])

        points.append(forward_kinematics(configuration))

    return np.asarray(points, dtype=float)


def analyse_workspace(workspace):
    """Calculate numerical workspace statistics."""

    try:
        workspace = np.asarray(workspace, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Workspace must contain numerical coordinates.")

    if workspace.size == 0:
        raise ValueError("Workspace data must not be empty.")

    if workspace.ndim != 2 or workspace.shape[1] != 3:
        raise ValueError("Workspace data must have shape (N, 3).")

    if not np.all(np.isfinite(workspace)):
        raise ValueError("Workspace coordinates must be finite.")

    minimum = np.min(workspace, axis=0)
    maximum = np.max(workspace, axis=0)

    radial_reach = np.sqrt(
        workspace[:, 0] ** 2 + workspace[:, 1] ** 2
    )

    return {
        "minimum": minimum,
        "maximum": maximum,
        "x_range": maximum[0] - minimum[0],
        "y_range": maximum[1] - minimum[1],
        "z_range": maximum[2] - minimum[2],
        "maximum_radial_reach": float(np.max(radial_reach)),
        "sample_count": int(workspace.shape[0])
    }


# ==============================================================================
# WORKING ENVELOPE GENERATION
# ==============================================================================

def generate_envelope_mesh():
    """Generate a revolved vertical-wall and dome working envelope."""

    base_offset = LINK_2_LENGTH
    total_arm_length = LINK_3_LENGTH + LINK_4_LENGTH

    z_wall = np.linspace(PRISMATIC_MIN, PRISMATIC_MAX, 16)

    r_wall = np.full_like(
        z_wall,
        base_offset + total_arm_length
    )

    phi = np.linspace(0, np.pi / 2, 16)

    r_dome = (
        base_offset + total_arm_length * np.cos(phi)
    )

    z_dome = (
        PRISMATIC_MAX + total_arm_length * np.sin(phi)
    )

    r_profile = np.concatenate([r_wall, r_dome])
    z_profile = np.concatenate([z_wall, z_dome])

    theta = np.linspace(0, 2 * np.pi, 36)

    Theta, Index = np.meshgrid(
        theta,
        np.arange(len(r_profile))
    )

    R_grid = r_profile[Index]
    Z_grid = z_profile[Index]

    X = R_grid * np.cos(Theta)
    Y = R_grid * np.sin(Theta)

    return X, Y, Z_grid


def generate_workspace_envelope(workspace, z_bins=50, angle_samples=30):
    """Generate a radial envelope mesh from sampled workspace points."""

    try:
        workspace = np.asarray(workspace, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Workspace must contain numerical coordinates.")

    if workspace.size == 0:
        raise ValueError("Workspace data must not be empty.")

    if workspace.ndim != 2 or workspace.shape[1] != 3:
        raise ValueError("Workspace data must have shape (N, 3).")

    if not np.all(np.isfinite(workspace)):
        raise ValueError("Workspace coordinates must be finite.")

    if (
        isinstance(z_bins, bool)
        or not isinstance(z_bins, (int, np.integer))
        or z_bins < 2
    ):
        raise ValueError("Height bin count must be an integer of at least 2.")

    if (
        isinstance(angle_samples, bool)
        or not isinstance(angle_samples, (int, np.integer))
        or angle_samples < 3
    ):
        raise ValueError("Angle sample count must be an integer of at least 3.")

    z_values = np.linspace(
        np.min(workspace[:, 2]),
        np.max(workspace[:, 2]),
        z_bins
    )
    angles = np.linspace(0.0, 2 * np.pi, angle_samples)

    radial_reach = np.sqrt(
        workspace[:, 0] ** 2 + workspace[:, 1] ** 2
    )

    radial_profile = np.zeros(z_bins)
    for index, z_value in enumerate(z_values):
        if z_bins == 1:
            nearest = workspace[:, 2] == z_value
        else:
            lower = z_values[index - 1] if index > 0 else z_value
            upper = z_values[index + 1] if index < z_bins - 1 else z_value
            nearest = (
                (workspace[:, 2] >= lower)
                & (workspace[:, 2] <= upper)
            )

        if np.any(nearest):
            radial_profile[index] = np.max(radial_reach[nearest])
        else:
            radial_profile[index] = np.max(radial_reach)

    # The PRRR arm links have a maximum radial reach of 0.9 m.
    radial_profile = np.minimum(radial_profile, LINK_3_LENGTH + LINK_4_LENGTH)
    Radius, Angles = np.meshgrid(radial_profile, angles, indexing="ij")
    Z, _ = np.meshgrid(z_values, angles, indexing="ij")
    X = Radius * np.cos(Angles)
    Y = Radius * np.sin(Angles)

    return X, Y, Z


# ==============================================================================
# 3D ROBOT DRAWING FUNCTIONS
# ==============================================================================

def draw_link(ax, start, end, color, radius=LINK_RADIUS):
    """Draw a solid cylindrical robot link using lightweight geometry."""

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

    angle = np.linspace(0, 2 * np.pi, 12)
    distance = np.linspace(0, length, 5)

    angle_grid, distance_grid = np.meshgrid(angle, distance)

    cos_angle = np.cos(angle_grid)
    sin_angle = np.sin(angle_grid)

    x = (
        start[0] + direction[0] * distance_grid
        + radius * (vector1[0] * cos_angle + vector2[0] * sin_angle)
    )

    y = (
        start[1] + direction[1] * distance_grid
        + radius * (vector1[1] * cos_angle + vector2[1] * sin_angle)
    )

    z = (
        start[2] + direction[2] * distance_grid
        + radius * (vector1[2] * cos_angle + vector2[2] * sin_angle)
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

    u = np.linspace(0, 2 * np.pi, 10)
    v = np.linspace(0, np.pi, 8)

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
    """Draw the cylindrical robot turret."""

    position = np.asarray(position, dtype=float)

    theta = np.linspace(0, 2 * np.pi, 16)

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
# ROBOT VISUALISATION
# ==============================================================================

def draw_robot_on_axes(ax, q):
    """Draw the complete PRRR robot on a 3D axes."""

    positions = calculate_joint_positions(q)

    base, joint_1, joint_2, joint_3, joint_4 = positions

    draw_link(ax, base, joint_1, LINK_COLORS[0])
    draw_turret(ax, joint_2)
    draw_link(ax, joint_2, joint_3, LINK_COLORS[2])
    draw_link(ax, joint_3, joint_4, LINK_COLORS[3])

    draw_joint(ax, joint_1, LINK_COLORS[0])
    draw_joint(ax, joint_2, LINK_COLORS[1])
    draw_joint(ax, joint_3, LINK_COLORS[2])
    draw_joint(ax, joint_4, LINK_COLORS[3])

    ax.text(*base, " Base", color=TEXT_COLOR, fontsize=8)
    ax.text(*joint_1, " J1", color=TEXT_COLOR, fontsize=8)
    ax.text(*joint_2, " J2", color=TEXT_COLOR, fontsize=8)
    ax.text(*joint_3, " J3", color=TEXT_COLOR, fontsize=8)
    ax.text(*joint_4, " J4", color=TEXT_COLOR, fontsize=8)

    ax.set_title(
        "PRRR Industrial Manipulator",
        fontsize=13,
        fontweight="bold",
        color=TEXT_COLOR,
        pad=12
    )

    ax.set_xlabel("X Position (m)", labelpad=6)
    ax.set_ylabel("Y Position (m)", labelpad=6)
    ax.set_zlabel("Z Position (m)", labelpad=6)

    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_zlim(
        PRISMATIC_MIN,
        PRISMATIC_MAX + LINK_3_LENGTH + LINK_4_LENGTH
    )

    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=45)


# ==============================================================================
# NUMERICAL WORKSPACE AND LIVE JOINT INFORMATION PANEL
# ==============================================================================

def draw_workspace_information(ax, statistics, q):
    """Display live joint values."""

    ax.clear()
    ax.axis("off")
    del statistics

    ax.text(
        0.04,
        0.97,
        "LIVE JOINT CONFIGURATION",
        transform=ax.transAxes,
        fontsize=13,
        color=ACCENT_COLOR,
        fontweight="bold",
        verticalalignment="top"
    )

    joint_labels = [
        "J1 Prismatic",
        "J2 Base",
        "J3 Shoulder",
        "J4 Elbow"
    ]

    joint_units = ["m", "deg", "deg", "deg"]

    joint_texts = []
    y = 0.87

    for index in range(4):
        text_artist = ax.text(
            0.04,
            y,
            f"{joint_labels[index]:16s} "
            f"{q[index]:8.3f} {joint_units[index]}",
            transform=ax.transAxes,
            fontsize=12,
            color=TEXT_COLOR,
            verticalalignment="top",
            family="monospace",
            fontweight="bold"
        )

        joint_texts.append(text_artist)
        y -= 0.09

    return joint_texts


# ==============================================================================
# LIVE ROBOT ANIMATION AND WORKSPACE VISUALISATION
# ==============================================================================

def display_robot(start, end, workspace=None):
    """
    Display the animated robot, workspace information and envelope toggle.

    Left:
        Animated solid PRRR robot and working-envelope wireframe.

    Right:
        Workspace statistics and live joint configuration.

    Bottom:
        Working-envelope enable/disable checkbox.
    """

    start = validate_joint_configuration(start)
    end = validate_joint_configuration(end)

    if workspace is None:
        workspace = calculate_workspace(
            num_samples=3500,
            seed=42
        )

    statistics = analyse_workspace(workspace)

    # A lighter animation trajectory improves rendering performance.
    trajectory = plan_joint_trajectory(
        start,
        end,
        num_points=45
    )

    # Generate the envelope only once.
    env_X, env_Y, env_Z = generate_envelope_mesh()

    fig = plt.figure(
        figsize=(14, 8),
        facecolor=BACKGROUND_COLOR
    )

    fig.suptitle(
        "INDUSTRIAL MANIPULATOR - LIVE WORKSPACE VISUALISATION",
        fontsize=15,
        fontweight="bold",
        color=TEXT_COLOR,
        y=0.96
    )

    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=[1.55, 1],
        left=0.04,
        right=0.97,
        top=0.87,
        bottom=0.17,
        wspace=0.13
    )

    robot_ax = fig.add_subplot(
        grid[0, 0],
        projection="3d"
    )

    information_ax = fig.add_subplot(grid[0, 1])

    # Panel is created once; only the joint values are updated.
    joint_texts = draw_workspace_information(
        information_ax,
        statistics,
        trajectory[0]
    )

    envelope_state = {"visible": True}
    current_frame = {"value": 0}

    joint_labels = [
        "J1 Prismatic",
        "J2 Base",
        "J3 Shoulder",
        "J4 Elbow"
    ]

    joint_units = ["m", "deg", "deg", "deg"]

    def update(frame):
        """Update the robot and live numerical joint values."""

        frame = int(frame) % len(trajectory)
        current_frame["value"] = frame

        q = trajectory[frame]

        robot_ax.clear()

        if envelope_state["visible"]:
            robot_ax.plot_wireframe(
                env_X,
                env_Y,
                env_Z,
                color=ENVELOPE_COLOR,
                alpha=0.28,
                rstride=2,
                cstride=3,
                linewidth=0.55
            )

        draw_robot_on_axes(robot_ax, q)

        for index, text_artist in enumerate(joint_texts):
            text_artist.set_text(
                f"{joint_labels[index]:16s} "
                f"{q[index]:8.3f} {joint_units[index]}"
            )

        return joint_texts

    # Draw the initial robot before the animation begins.
    update(0)

    # --------------------------------------------------------------------------
    # WORKING ENVELOPE TOGGLE
    # --------------------------------------------------------------------------

    checkbox_ax = fig.add_axes([
        0.405,
        0.055,
        0.28,
        0.075
    ])

    checkbox_ax.set_facecolor("#F8EDF4")

    envelope_checkbox = CheckButtons(
        checkbox_ax,
        ["Show Working Envelope"],
        [True]
    )

    # Improve checkbox appearance.
    for label in envelope_checkbox.labels:
        label.set_color(TEXT_COLOR)
        label.set_fontsize(10)

    def toggle_envelope(label):
        """Enable or disable the working-envelope wireframe."""

        if label == "Show Working Envelope":
            envelope_state["visible"] = envelope_checkbox.get_status()[0]

        update(current_frame["value"])
        fig.canvas.draw_idle()

    envelope_checkbox.on_clicked(toggle_envelope)

    fig.text(
        0.045,
        0.075,
        "LIVE ROBOT MOVEMENT",
        fontsize=9,
        fontweight="bold",
        color=ACCENT_COLOR
    )

    fig.text(
        0.045,
        0.045,
        "Workspace analysis and joint monitoring",
        fontsize=8,
        color=TEXT_COLOR
    )

    # --------------------------------------------------------------------------
    # ANIMATION
    # --------------------------------------------------------------------------

    robot_animation = FuncAnimation(
        fig,
        update,
        frames=len(trajectory),
        interval=100,
        repeat=True,
        blit=False,
        cache_frame_data=False
    )

    # Keep references alive while the figure is open.
    fig._robot_animation = robot_animation
    fig._envelope_checkbox = envelope_checkbox

    return robot_animation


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

    # FORWARD KINEMATICS
    print("\nFORWARD KINEMATICS")
    print("=" * 50)

    initial_position = forward_kinematics(initial_configuration)

    print("Initial end-effector position:", initial_position)

    # INVERSE KINEMATICS
    print("\nINVERSE KINEMATICS")
    print("=" * 50)

    calculated_configuration = inverse_kinematics(
        initial_position,
        q4=INITIAL_ELBOW_ANGLE
    )

    print("Calculated joint configuration:")
    print(calculated_configuration)

    # TRAJECTORY PLANNING
    print("\nTRAJECTORY PLANNING")
    print("=" * 50)

    trajectory = plan_joint_trajectory(
        initial_configuration,
        final_configuration,
        num_points=100
    )

    print("Trajectory generated successfully.")
    print("Number of trajectory points:", len(trajectory))
    print("Starting configuration:", trajectory[0])
    print("Ending configuration:", trajectory[-1])

    # WORKSPACE ANALYSIS
    print("\nWORKSPACE ANALYSIS")
    print("=" * 50)

    workspace = calculate_workspace(
        num_samples=3500,
        seed=42
    )

    workspace_statistics = analyse_workspace(workspace)

    print("Workspace samples:", workspace_statistics["sample_count"])
    print("Minimum XYZ:", workspace_statistics["minimum"])
    print("Maximum XYZ:", workspace_statistics["maximum"])
    print("X range:", workspace_statistics["x_range"])
    print("Y range:", workspace_statistics["y_range"])
    print("Z range:", workspace_statistics["z_range"])

    print(
        "Maximum radial reach:",
        workspace_statistics["maximum_radial_reach"]
    )

    # LIVE ROBOT VISUALISATION
    print("\nSTARTING LIVE ROBOT VISUALISATION")
    print("=" * 50)

    robot_animation = display_robot(
        initial_configuration,
        final_configuration,
        workspace
    )

    plt.show()
