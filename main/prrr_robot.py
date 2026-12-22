"""
PDE4431 Coursework 2
Industrial Manipulator Kinematics Modelling

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Four-joint PRRR industrial manipulator:
J1 - Prismatic vertical lift
J2 - Revolute base yaw
J3 - Revolute shoulder
J4 - Revolute elbow

Features:
- Standard Denavit-Hartenberg transformations
- Forward and inverse kinematics
- Joint-space and Cartesian trajectory planning
- Workspace analysis
- 3D robot visualisation
- Wooden worktable with marked pickup spots
- Rotated, open-front three-level bookshelf
- Three objects with distinct shelf positions
- Animated pick-and-place with Home returns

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
from matplotlib.colors import to_rgba
from matplotlib.widgets import Button
from matplotlib.patches import FancyBboxPatch, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# =============================================================================
# ROBOT CONFIGURATION
# =============================================================================

LINK_1_LENGTH = 1.2
LINK_2_LENGTH = 0.0
LINK_3_LENGTH = 0.5
LINK_4_LENGTH = 0.4

PRISMATIC_MIN = 0.0
PRISMATIC_MAX = 1.2

BASE_MIN, BASE_MAX = -180.0, 180.0
SHOULDER_MIN, SHOULDER_MAX = -90.0, 90.0
ELBOW_MIN, ELBOW_MAX = -135.0, 135.0

JOINT_LIMITS = {
    2: (BASE_MIN, BASE_MAX),
    3: (SHOULDER_MIN, SHOULDER_MAX),
    4: (ELBOW_MIN, ELBOW_MAX)
}

INITIAL_EXTENSION = 0.6
INITIAL_BASE_ANGLE = 30.0
INITIAL_SHOULDER_ANGLE = 20.0
INITIAL_ELBOW_ANGLE = -25.0


LINK_COLORS = ["#F4A7B9", "#CDB4DB", "#FFC8A2", "#A8DADC"]

BACKGROUND_COLOR = "#FFF9FC"
TEXT_COLOR = "#665363"
ACCENT_COLOR = "#B889A8"
ENVELOPE_COLOR = "#4B2670"


# =============================================================================
# WORKCELL CONFIGURATION
# =============================================================================

# Original table dimensions and position.
TABLE_TOP_Z = 0.18
TABLE_WIDTH = 0.90
TABLE_DEPTH = 0.70
TABLE_X = 0.58
TABLE_Y = 0.0

# Objects.
OBJECT_RADIUS = 0.055
OBJECT_COLORS = ["#E85D75", "#58B98A", "#4D8DDA"]
OBJECT_NAMES = ["Red object", "Green object", "Blue object"]

# Bookshelf centre and size.
SHELF_X = -0.705
SHELF_Y = 0.0
SHELF_WIDTH = 0.90
SHELF_DEPTH = 0.50

# 90 degrees puts the long side parallel to the Y axis (left wall),
# with the open front facing the robot.
SHELF_ROTATION_DEG = 90.0
SHELF_ROTATION = np.radians(SHELF_ROTATION_DEG)

SHELF_POST_WIDTH = 0.035

# Three platforms stacked vertically.
SHELF_A_Z = 0.50
SHELF_B_Z = 0.78
SHELF_C_Z = 1.06

SHELF_LEVELS = [SHELF_A_Z, SHELF_B_Z, SHELF_C_Z]
SHELF_LABELS = ["SHELF A", "SHELF B", "SHELF C"]

# Shelf colours.
SHELF_WOOD = "#E6C9A8"
SHELF_FRAME = "#7D6276"
SHELF_BACK = "#EFE3EC"
WOOD_EDGE = "#8A6A55"

# Object positions in local bookshelf coordinates.
SHELF_LOCAL_OBJECT_POSITIONS = [
    (0.00, 0.00),    # Red: centre of Shelf A
    (-0.18, -0.08),  # Green: corner of Shelf B
    (0.18, 0.08)     # Blue: opposite corner of Shelf C
]
APPROACH_HEIGHT = 0.12
NUMBER_OF_OBJECTS = 3


# =============================================================================
# COORDINATE TRANSFORMATIONS FOR THE ROTATED BOOKSHELF
# =============================================================================

def shelf_local_to_world(u, v):
    """Convert bookshelf-local horizontal coordinates to world coordinates."""

    c = np.cos(SHELF_ROTATION)
    s = np.sin(SHELF_ROTATION)

    x = SHELF_X + u * c - v * s
    y = SHELF_Y + u * s + v * c

    return np.array([x, y], dtype=float)


def shelf_world_to_local(x, y):
    """Convert world horizontal coordinates into bookshelf-local coordinates."""

    dx = x - SHELF_X
    dy = y - SHELF_Y

    c = np.cos(SHELF_ROTATION)
    s = np.sin(SHELF_ROTATION)

    u = dx * c + dy * s
    v = -dx * s + dy * c

    return np.array([u, v], dtype=float)


# =============================================================================
# DENAVIT-HARTENBERG TRANSFORMATION
# =============================================================================

def dh_transform(a, alpha, d, theta):
    """Calculate a standard DH homogeneous transformation."""

    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)

    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0]
    ], dtype=float)


# =============================================================================
# JOINT LIMIT CHECKING
# =============================================================================

def check_joint_limits(q):
    """Check all four joint variables against their limits."""

    try:
        q = np.asarray(q, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Joint variables must be numerical.") from exc

    if q.shape != (4,):
        raise ValueError("Exactly four joint variables are required.")

    if not np.all(np.isfinite(q)):
        raise ValueError("Joint variables must be finite.")

    if not PRISMATIC_MIN <= q[0] <= PRISMATIC_MAX:
        raise ValueError(
            f"J1 must be between {PRISMATIC_MIN} and "
            f"{PRISMATIC_MAX} metres."
        )

    for joint_number, (minimum, maximum) in JOINT_LIMITS.items():
        angle = q[joint_number - 1]

        if not minimum <= angle <= maximum:
            raise ValueError(
                f"J{joint_number} must be between "
                f"{minimum} and {maximum} degrees."
            )

    return True


def validate_joint_configuration(q):
    """Validate and return a four-element joint configuration."""

    check_joint_limits(q)
    return np.asarray(q, dtype=float)


# =============================================================================
# FORWARD KINEMATICS
# =============================================================================

def forward_kinematics(q, return_all=False):
    """Calculate the end-effector position using the standard DH model."""

    q = validate_joint_configuration(q)

    T01 = dh_transform(0, 0, q[0], 0)
    T12 = dh_transform(0, np.pi / 2, 0, np.radians(q[1]))
    T23 = dh_transform(LINK_3_LENGTH, 0, 0, np.radians(q[2]))
    T34 = dh_transform(LINK_4_LENGTH, 0, 0, np.radians(q[3]))

    T02 = T01 @ T12
    T03 = T02 @ T23
    T04 = T03 @ T34

    if return_all:
        return {"T01": T01, "T02": T02, "T03": T03, "T04": T04}

    return T04[:3, 3].copy()


# =============================================================================
# INVERSE KINEMATICS
# =============================================================================

def inverse_kinematics(target, q4=INITIAL_ELBOW_ANGLE):
    """Find a valid four-joint configuration for a target XYZ position."""

    try:
        target = np.asarray(target, dtype=float)
        q4 = float(q4)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Target and elbow angle must be numerical."
        ) from exc

    if target.shape != (3,):
        raise ValueError("Target must contain exactly three coordinates.")

    if not np.all(np.isfinite(target)) or not np.isfinite(q4):
        raise ValueError("Target and elbow angle must be finite.")

    if not ELBOW_MIN <= q4 <= ELBOW_MAX:
        raise ValueError("Elbow angle is outside its joint limits.")

    x, y, z = target

    radial_target = float(np.hypot(x, y))
    theta2 = float(np.degrees(np.arctan2(y, x)))
    elbow = np.radians(q4)

    best_candidate = None
    best_error = np.inf

    for theta3 in np.linspace(SHOULDER_MIN, SHOULDER_MAX, 3601):
        shoulder = np.radians(theta3)

        radial_reach = (
            LINK_3_LENGTH * np.cos(shoulder)
            + LINK_4_LENGTH * np.cos(shoulder + elbow)
        )

        vertical_arm_height = (
            LINK_3_LENGTH * np.sin(shoulder)
            + LINK_4_LENGTH * np.sin(shoulder + elbow)
        )

        q1 = float(z - vertical_arm_height)

        candidate = np.array([q1, theta2, theta3, q4], dtype=float)

        try:
            validate_joint_configuration(candidate)
        except ValueError:
            continue

        radial_error = abs(radial_reach - radial_target)

        if radial_error < best_error:
            best_error = radial_error
            best_candidate = candidate

        if radial_error <= 1e-7:
            actual_error = np.linalg.norm(
                forward_kinematics(candidate) - target
            )

            if actual_error <= 1e-7:
                return candidate

    if best_candidate is not None:
        actual_error = np.linalg.norm(
            forward_kinematics(best_candidate) - target
        )

        if actual_error <= 1e-4:
            return best_candidate

    raise ValueError(
        "Target cannot be reached with the selected elbow angle "
        "and joint limits."
    )


# =============================================================================
# JOINT POSITION EXTRACTION
# =============================================================================

def calculate_joint_positions(q):
    """Return XYZ positions of the base and four robot joints."""

    transforms = forward_kinematics(q, return_all=True)

    return [np.array([0.0, 0.0, 0.0])] + [
        transforms[name][:3, 3].copy()
        for name in ("T01", "T02", "T03", "T04")
    ]


# =============================================================================
# QUINTIC TRAJECTORY INTERPOLATION
# =============================================================================

def smoothstep(t):
    """Quintic interpolation with zero endpoint velocity and acceleration."""

    t = float(t)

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
        raise ValueError("Number of points must be an integer.")

    if num_points < 2:
        raise ValueError("At least two trajectory points are required.")

    time_values = np.linspace(0.0, 1.0, num_points)
    cosine_time = 0.5 - 0.5 * np.cos(np.pi * time_values)

    return np.asarray([
        start + smoothstep(t) * (end - start)
        for t in cosine_time
    ], dtype=float)


# =============================================================================
# CARTESIAN TRAJECTORY PLANNING
# =============================================================================

def plan_cartesian_path(start_xyz, end_xyz, num_points=20):
    """Generate Cartesian XYZ waypoints using quintic interpolation."""

    start_xyz = np.asarray(start_xyz, dtype=float)
    end_xyz = np.asarray(end_xyz, dtype=float)

    if start_xyz.shape != (3,) or end_xyz.shape != (3,):
        raise ValueError("Both endpoints must contain XYZ coordinates.")

    if not np.all(np.isfinite(start_xyz)):
        raise ValueError("Start coordinates must be finite.")

    if not np.all(np.isfinite(end_xyz)):
        raise ValueError("End coordinates must be finite.")

    if isinstance(num_points, bool) or not isinstance(
        num_points, (int, np.integer)
    ) or num_points < 2:
        raise ValueError("At least two Cartesian points are required.")

    time_values = np.linspace(0.0, 1.0, num_points)

    return np.asarray([
        start_xyz + smoothstep(t) * (end_xyz - start_xyz)
        for t in time_values
    ], dtype=float)


def cartesian_path_to_joint_trajectory(
    start_xyz,
    end_xyz,
    q4=INITIAL_ELBOW_ANGLE,
    num_points=20
):
    """Convert Cartesian waypoints into joint configurations."""

    cartesian_points = plan_cartesian_path(start_xyz, end_xyz, num_points)

    return np.asarray([
        inverse_kinematics(point, q4=q4)
        for point in cartesian_points
    ], dtype=float)


# =============================================================================
# WORKSPACE ANALYSIS
# =============================================================================

def calculate_workspace(num_samples, seed=None):
    """Sample valid configurations and calculate end-effector positions."""

    if isinstance(num_samples, bool) or not isinstance(
        num_samples, (int, np.integer)
    ):
        raise ValueError("Number of samples must be an integer.")

    if num_samples <= 0:
        raise ValueError("Number of samples must be positive.")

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
    """Calculate workspace minimum, maximum and range statistics."""

    workspace = np.asarray(workspace, dtype=float)

    if workspace.ndim != 2 or workspace.shape[1] != 3:
        raise ValueError("Workspace must have shape (N, 3).")

    if len(workspace) == 0 or not np.all(np.isfinite(workspace)):
        raise ValueError("Workspace must contain finite coordinates.")

    minimum = np.min(workspace, axis=0)
    maximum = np.max(workspace, axis=0)
    radial = np.hypot(workspace[:, 0], workspace[:, 1])

    return {
        "minimum": minimum,
        "maximum": maximum,
        "x_range": maximum[0] - minimum[0],
        "y_range": maximum[1] - minimum[1],
        "z_range": maximum[2] - minimum[2],
        "maximum_radial_reach": float(np.max(radial)),
        "sample_count": len(workspace)
    }


def generate_envelope_mesh():
    """Generate a simple revolved workspace-envelope wireframe."""

    total_arm_length = LINK_3_LENGTH + LINK_4_LENGTH

    z_wall = np.linspace(PRISMATIC_MIN, PRISMATIC_MAX, 16)
    r_wall = np.full_like(z_wall, total_arm_length)

    phi = np.linspace(0, np.pi / 2, 16)
    r_dome = total_arm_length * np.cos(phi)
    z_dome = PRISMATIC_MAX + total_arm_length * np.sin(phi)

    radius = np.concatenate([r_wall, r_dome])
    height = np.concatenate([z_wall, z_dome])

    theta = np.linspace(0, 2 * np.pi, 36)
    theta_grid, index = np.meshgrid(theta, np.arange(len(radius)))

    r_grid = radius[index]
    z_grid = height[index]

    return (
        r_grid * np.cos(theta_grid),
        r_grid * np.sin(theta_grid),
        z_grid
    )


def generate_workspace_envelope(workspace, z_bins=50, angle_samples=30):
    """Generate a sampled radial workspace envelope."""

    workspace = np.asarray(workspace, dtype=float)

    if workspace.ndim != 2 or workspace.shape[1] != 3:
        raise ValueError("Workspace must have shape (N, 3).")

    if len(workspace) == 0:
        raise ValueError("Workspace must not be empty.")

    z_values = np.linspace(
        workspace[:, 2].min(), workspace[:, 2].max(), z_bins
    )
    angles = np.linspace(0, 2 * np.pi, angle_samples)
    radial = np.hypot(workspace[:, 0], workspace[:, 1])
    profile = np.zeros(z_bins)

    for i in range(z_bins):
        lower = z_values[max(0, i - 1)]
        upper = z_values[min(z_bins - 1, i + 1)]

        selected = (workspace[:, 2] >= lower) & (workspace[:, 2] <= upper)

        profile[i] = (
            np.max(radial[selected])
            if np.any(selected)
            else np.max(radial)
        )

    profile = np.minimum(profile, LINK_3_LENGTH + LINK_4_LENGTH)

    radius_grid, angle_grid = np.meshgrid(profile, angles, indexing="ij")
    z_grid, _ = np.meshgrid(z_values, angles, indexing="ij")

    return (
        radius_grid * np.cos(angle_grid),
        radius_grid * np.sin(angle_grid),
        z_grid
    )


# =============================================================================
# FLAT OBJECT DRAWING
# =============================================================================

def draw_object(ax, position, color):
    """Draw an object as a flat square."""

    ax.plot(*[[value] for value in position], "s", color=color,
            markersize=14, zorder=5)


# =============================================================================
# ROBOT, TABLE AND SHELF
# =============================================================================

def draw_frames(ax, q):
    """Draw DH frame axes: X red, Y green, Z blue."""

    transforms = forward_kinematics(q, return_all=True)

    # Frame 1 sits at the same point as frame 2, so it is left out.
    frames = [np.eye(4)] + [transforms[k] for k in ("T02", "T03", "T04")]

    for T in frames:
        for column, color in enumerate(("#E11D1D", "#138A13", "#1B1BD6")):
            ax.quiver(*T[:3, 3], *T[:3, column], length=0.16, color=color,
                      linewidth=2, arrow_length_ratio=0.3, zorder=6)


def draw_robot_on_axes(ax, q):
    """Same robot, without the overlapping joint labels, on a cleaner grid."""
    base, j1, j2, j3, j4 = calculate_joint_positions(q)

    points = (base, j1, j2, j3, j4)
    for start, end, color in zip(points[:-1], points[1:], LINK_COLORS):
        ax.plot(*zip(start, end), color=color, linewidth=8,
                solid_capstyle="round", zorder=4)

    for point, color in zip((j1, j2, j3, j4), LINK_COLORS):
        ax.plot(*[[value] for value in point], "o", color=color,
                markersize=12, zorder=4)

    draw_frames(ax, q)

    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_zticks([0, 0.5, 1, 1.5])
    ax.tick_params(labelsize=7, colors="#9A8796", pad=0)
    ax.set_xlabel("X (m)", fontsize=8, color=TEXT_COLOR)
    ax.set_ylabel("Y (m)", fontsize=8, color=TEXT_COLOR)
    ax.set_zlabel("Z (m)", fontsize=8, color=TEXT_COLOR)



def _box(ax, x, y, z, color, to_world=None, edge=WOOD_EDGE):
    """Draw a solid box with crisp outlines (optionally in shelf coordinates)."""
    corners = [(a, b, c) for c in z
               for a, b in ((x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1]))]
    if to_world is not None:
        corners = [(*to_world(a, b), c) for a, b, c in corners]
    order = ([0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
             [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7])
    ax.add_collection3d(Poly3DCollection(
        [[corners[i] for i in face] for face in order],
        facecolors=color, edgecolors=edge, linewidths=0.6))


def draw_table(ax):
    """Workbench: dark legs, apron, wooden top and marked pickup spots."""
    x0, x1 = TABLE_X - TABLE_WIDTH / 2, TABLE_X + TABLE_WIDTH / 2
    y0, y1 = TABLE_Y - TABLE_DEPTH / 2, TABLE_Y + TABLE_DEPTH / 2
    under = TABLE_TOP_Z - 0.04

    for x in (x0 + 0.03, x1 - 0.07):
        for y in (y0 + 0.03, y1 - 0.07):
            _box(ax, (x, x + 0.04), (y, y + 0.04), (0.0, under),
                 "#5E5660", edge="#453F47")

    _box(ax, (x0 + 0.03, x1 - 0.03), (y0 + 0.03, y1 - 0.03),
         (under - 0.035, under), "#B08A70")
    _box(ax, (x0, x1), (y0, y1), (under, TABLE_TOP_Z), "#DDB892")

    # Coloured rings showing where each object is picked up.
    ring = np.linspace(0, 2 * np.pi, 40)
    for point, color in zip(scene_positions()[0], OBJECT_COLORS):
        ax.plot(point[0] + 0.075 * np.cos(ring),
                point[1] + 0.075 * np.sin(ring),
                np.full_like(ring, TABLE_TOP_Z + 0.002),
                color=color, linewidth=1.8)


def draw_shelf(ax):
    """Open-front bookshelf with a back panel, frame and wooden boards."""
    w, d, p = SHELF_WIDTH / 2, SHELF_DEPTH / 2, SHELF_POST_WIDTH
    top = SHELF_C_Z + 0.14
    local = shelf_local_to_world

    def post(u, v):
        _box(ax, (u, u + p), (v, v + p), (0.0, top),
             SHELF_FRAME, local, "#5F4A59")

    # The long side runs along the left wall and the other long side is open.
    # Draw from back to front so nothing overlaps wrongly.
    _box(ax, (-w, w), (d - 0.012, d), (SHELF_A_Z - 0.03, top),
         SHELF_BACK, local, "#BBA5B7")
    post(w - p, d - p)
    post(-w, d - p)

    for level in SHELF_LEVELS:          # bottom to top
        _box(ax, (-w, w), (-d, d), (level - 0.025, level),
             SHELF_WOOD, local)

        # Ring showing exactly where this shelf's object rests.
        i = SHELF_LEVELS.index(level)
        cx, cy = local(*SHELF_LOCAL_OBJECT_POSITIONS[i])
        ring = np.linspace(0, 2 * np.pi, 40)
        ax.plot(cx + 0.075 * np.cos(ring), cy + 0.075 * np.sin(ring),
                np.full_like(ring, level + 0.002),
                color=OBJECT_COLORS[i], linewidth=1.8, zorder=1)

    post(w - p, -d)
    post(-w, -d)

    for letter, level in zip("ABC", SHELF_LEVELS):
        x, y = local(-w - 0.06, -d)
        ax.text(x, y, level, letter, color="white", fontsize=8,
                fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.25",
                          fc=SHELF_FRAME, ec="none"))

# =============================================================================
# LIVE INFORMATION PANEL
# =============================================================================

def draw_information_panel(ax, q, frame, total_frames,
                           active_label, completed):
    """Three tidy cards: joints, mission progress and object destinations."""
    ax.clear()
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def card(y, height, title):
        ax.add_patch(FancyBboxPatch(
            (0.02, y), 0.96, height,
            boxstyle="round,pad=0,rounding_size=0.025",
            facecolor="white", edgecolor="#E6D5E0", linewidth=1.2))
        write(0.07, y + height - 0.05, title, 11.5, weight="bold")

    def write(x, y, text, size=9.5, color=TEXT_COLOR,
              weight="normal", align="left"):
        ax.text(x, y, text, fontsize=size, color=color,
                fontweight=weight, ha=align, va="center")

    def bar(x, y, width, fraction, color):
        ax.add_patch(Rectangle((x, y), width, 0.012, color="#F1E6EE"))
        ax.add_patch(Rectangle(
            (x, y), width * float(np.clip(fraction, 0, 1)), 0.012,
            color=color))

    # Joint values, each with a bar showing its position within its limits.
    card(0.60, 0.39, "Joint configuration")
    rows = [
        ("J1  Lift", PRISMATIC_MIN, PRISMATIC_MAX, f"{q[0]:.2f} m"),
        ("J2  Base", BASE_MIN, BASE_MAX, f"{q[1]:.1f}°"),
        ("J3  Shoulder", SHOULDER_MIN, SHOULDER_MAX, f"{q[2]:.1f}°"),
        ("J4  Elbow", ELBOW_MIN, ELBOW_MAX, f"{q[3]:.1f}°"),
    ]
    for i, (name, low, high, value) in enumerate(rows):
        y = 0.875 - i * 0.063
        write(0.07, y, name)
        bar(0.37, y - 0.006, 0.36, (q[i] - low) / (high - low),
            LINK_COLORS[i])
        write(0.93, y, value, align="right", weight="bold")

    x, y, z = forward_kinematics(q)
    write(0.07, 0.628, f"End effector (m):  X {x:.2f}   Y {y:.2f}   Z {z:.2f}",
          9, weight="bold")

    # Mission status.
    progress = frame / max(total_frames - 1, 1)
    card(0.32, 0.25, "Mission")
    write(0.07, 0.45, active_label)
    bar(0.07, 0.40, 0.86, progress, ACCENT_COLOR)
    write(0.07, 0.36, f"{completed} of 3 objects placed", 9)
    write(0.93, 0.36, f"{progress:.0%}", 9, align="right", weight="bold")

    # Destinations.
    card(0.02, 0.27, "Destinations")
    rows = ("Shelf A, centre", "Shelf B, corner", "Shelf C, opposite corner")
    for i, place in enumerate(rows):
        y = 0.18 - i * 0.055
        ax.plot(0.09, y, "o", markersize=9, color=OBJECT_COLORS[i])
        write(0.14, y, OBJECT_NAMES[i])
        write(0.93, y, place, 9, align="right")


# =============================================================================
# WORKCELL OBJECT POSITIONS
# =============================================================================

def scene_positions():
    """
    Generate reachable table pickup points and rotated shelf targets.

    Red object: centre of Shelf A.
    Green object: one corner of Shelf B.
    Blue object: opposite corner of Shelf C.
    """

    pickup_z = TABLE_TOP_Z + OBJECT_RADIUS + 0.001

    pickup_shoulder = -48.0
    pickup_elbow = -25.0

    pickup_arm_height = (
        LINK_3_LENGTH * np.sin(np.radians(pickup_shoulder))
        + LINK_4_LENGTH * np.sin(np.radians(pickup_shoulder + pickup_elbow))
    )

    pickup_extension = pickup_z - pickup_arm_height

    pickups = np.asarray([
        forward_kinematics(
            [pickup_extension, base, pickup_shoulder, pickup_elbow]
        )
        for base in (-30.0, 0.0, 30.0)
    ], dtype=float)

    shelf_targets = []

    for level, (u, v) in zip(SHELF_LEVELS, SHELF_LOCAL_OBJECT_POSITIONS):
        xy = shelf_local_to_world(u, v)

        shelf_targets.append(
            np.array([xy[0], xy[1], level + OBJECT_RADIUS + 0.001])
        )

    return pickups, np.asarray(shelf_targets, dtype=float)


# =============================================================================
# PICK-AND-PLACE MISSION
# =============================================================================

def build_pick_place_mission(num_points_per_segment=24):
    """
    Generate the complete pick-and-place sequence.

    HOME
      -> RED pickup   -> Shelf A -> HOME
      -> GREEN pickup -> Shelf B -> HOME
      -> BLUE pickup  -> Shelf C -> HOME
    """

    if isinstance(num_points_per_segment, bool) or not isinstance(
        num_points_per_segment, (int, np.integer)
    ) or num_points_per_segment < 2:
        raise ValueError("At least two points are required per segment.")

    pickup_points, shelf_points = scene_positions()

    configurations = []
    object_events = []
    segment_labels = []

    q4 = INITIAL_ELBOW_ANGLE

    current_q = np.array([
        INITIAL_EXTENSION,
        INITIAL_BASE_ANGLE,
        INITIAL_SHOULDER_ANGLE,
        INITIAL_ELBOW_ANGLE
    ], dtype=float)

    lift = np.array([0.0, 0.0, APPROACH_HEIGHT])

    # Home is above the middle pickup position on the table.
    home = pickup_points[1] + lift

    def append_target(target_xyz, label, event=None):

        nonlocal current_q

        target_q = inverse_kinematics(target_xyz, q4=q4)

        segment = plan_joint_trajectory(
            current_q, target_q, num_points=num_points_per_segment
        )

        if configurations:
            segment = segment[1:]

        configurations.extend(segment)
        segment_labels.extend([label] * len(segment))

        current_q = target_q.copy()

        if event is not None:
            object_events.append((len(configurations) - 1, event))

    # Move to Home before beginning the task.
    append_target(home, "Move to HOME")

    for object_index in range(NUMBER_OF_OBJECTS):

        name = OBJECT_NAMES[object_index]
        pickup = pickup_points[object_index]
        shelf = shelf_points[object_index]

        append_target(pickup + lift, f"{name}: approach")
        append_target(pickup, f"{name}: pick",
                      event=("picked", object_index))
        append_target(pickup + lift, f"{name}: lift")
        append_target(shelf + lift, f"{name}: transfer")
        append_target(shelf, f"{name}: place",
                      event=("placed", object_index))
        append_target(shelf + lift, f"{name}: retreat")

        # Return to Home before the next object.
        append_target(home, f"Return HOME after {name}")

    return (
        np.asarray(configurations, dtype=float),
        pickup_points,
        shelf_points,
        object_events,
        segment_labels
    )


# =============================================================================
# JOINT GRAPHS
# =============================================================================

def plot_joint_graphs(trajectory, interval=0.075):
    """Plot the four joint variables over the whole mission."""

    time = np.arange(len(trajectory)) * interval
    names = ["J1 lift (m)", "J2 base (deg)",
             "J3 shoulder (deg)", "J4 elbow (deg)"]

    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(9, 8))

    for i, (ax, name) in enumerate(zip(axes, names)):
        ax.plot(time, trajectory[:, i], color=ACCENT_COLOR, linewidth=2)
        ax.set_ylabel(name, fontsize=9)
        ax.grid(alpha=0.3)

    axes[0].set_title("Joint trajectories", color=TEXT_COLOR)
    axes[-1].set_xlabel("Time (s, nominal)")
    fig.tight_layout()

    return fig


# =============================================================================
# MAIN 3D VISUALISATION
# =============================================================================

def display_robot(start=None, end=None, workspace=None):
    """Display the robot and animate the complete workcell mission."""

    del start, end

    if workspace is None:
        workspace = calculate_workspace(2500, seed=42)

    trajectory, pickup_points, shelf_points, events, labels = (
        build_pick_place_mission()
    )

    event_lookup = dict(events)
    object_positions = pickup_points.copy()

    carried_object = None
    placed = set()

    fig = plt.figure(figsize=(15, 9), facecolor=BACKGROUND_COLOR)

    fig.suptitle(
        "PRRR INDUSTRIAL MANIPULATOR | PICK-AND-PLACE SIMULATION",
        fontsize=15,
        fontweight="bold",
        color=TEXT_COLOR,
        y=0.96
    )

    grid = fig.add_gridspec(
        1, 2,
        width_ratios=[1.7, 1.0],
        left=0.02, right=0.975, top=0.91, bottom=0.11,
        wspace=0.08
    )

    robot_ax = fig.add_subplot(grid[0, 0], projection="3d")
    info_ax = fig.add_subplot(grid[0, 1])

    robot_ax.computed_zorder = False

    # Default: hide the envelope to keep the workcell clear.
    state = {"frame": 0, "envelope": False, "path": False, "paused": False}

    ee_path = np.array([forward_kinematics(q) for q in trajectory])

    env_x, env_y, env_z = generate_envelope_mesh()

    def update(frame):

        nonlocal carried_object

        frame = int(frame)
        state["frame"] = frame

        q = trajectory[frame]
        ee = forward_kinematics(q)

        # Apply pickup and placement events.
        if frame in event_lookup:
            action, object_index = event_lookup[frame]

            if action == "picked":
                carried_object = object_index

            elif action == "placed":
                object_positions[object_index] = (
                    shelf_points[object_index].copy()
                )
                placed.add(object_index)
                carried_object = None

        # The object follows the end-effector while carried.
        if carried_object is not None:
            object_positions[carried_object] = ee.copy()

        robot_ax.clear()

        draw_table(robot_ax)
        draw_shelf(robot_ax)

        # Optional working envelope.
        if state["envelope"]:
            robot_ax.plot_wireframe(
                env_x, env_y, env_z,
                color=ENVELOPE_COLOR,
                alpha=0.55,
                rstride=4,
                cstride=5,
                linewidth=0.7
            )

        draw_robot_on_axes(robot_ax, q)

        # Dashed: whole planned path. Solid: the part already travelled.
        if state["path"]:
            robot_ax.plot(*ee_path.T, "--", color="#999999",
                          linewidth=1, zorder=3)
            robot_ax.plot(*ee_path[:frame + 1].T, color="#D6006E",
                          linewidth=2, zorder=3)

        # Draw all objects, including any carried one.
        for index in range(NUMBER_OF_OBJECTS):
            draw_object(
                robot_ax,
                object_positions[index],
                OBJECT_COLORS[index]
            )

        robot_ax.set_xlim(-1.25, 1.20)
        robot_ax.set_ylim(-1.10, 1.10)
        robot_ax.set_zlim(0.0, 1.90)
        robot_ax.set_box_aspect((1.30, 1.15, 1.05), zoom=1.1)
        robot_ax.set_proj_type("ortho")
        robot_ax.view_init(elev=10, azim=23)
        robot_ax.grid(True, alpha=0.18)

        for axis in (robot_ax.xaxis, robot_ax.yaxis, robot_ax.zaxis):
            axis.pane.set_facecolor(BACKGROUND_COLOR)
            axis.pane.set_alpha(0.25)

        draw_information_panel(
            info_ax,
            q,
            frame,
            len(trajectory),
            labels[frame],
            len(placed)
        )

        return []

    update(0)

    def make_button(x, text, fill, hover, text_color):
        """Create a rounded button that changes colour under the mouse."""

        width, height = 0.11, 0.052
        button_ax = fig.add_axes([x, 0.028, width, height])
        button_ax.axis("off")

        fig_width, fig_height = fig.get_size_inches()
        pill = FancyBboxPatch(
            (0.01, 0.04), 0.98, 0.92,
            boxstyle="round,pad=0,rounding_size=0.09",
            mutation_aspect=(width * fig_width) / (height * fig_height),
            transform=button_ax.transAxes,
            facecolor=fill, edgecolor=ACCENT_COLOR, linewidth=1.4
        )
        button_ax.add_patch(pill)

        button = Button(button_ax, text)
        button.label.set(color=text_color, fontsize=10, fontweight="bold")

        def on_move(event):
            color = hover if event.inaxes is button_ax else fill

            if pill.get_facecolor() != to_rgba(color):
                pill.set_facecolor(color)
                fig.canvas.draw_idle()

        fig.canvas.mpl_connect("motion_notify_event", on_move)

        return button

    envelope_button = make_button(
        0.03, "Show envelope", "white", "#F6E8F1", TEXT_COLOR
    )

    def toggle_envelope(_event):
        state["envelope"] = not state["envelope"]
        envelope_button.label.set_text(
            "Hide envelope" if state["envelope"] else "Show envelope"
        )
        update(state["frame"])
        fig.canvas.draw_idle()

    envelope_button.on_clicked(toggle_envelope)
    fig._envelope_button = envelope_button

    path_button = make_button(
        0.15, "Show trajectory", "white", "#F6E8F1", TEXT_COLOR
    )

    def toggle_path(_event):
        state["path"] = not state["path"]
        path_button.label.set_text(
            "Hide trajectory" if state["path"] else "Show trajectory"
        )
        update(state["frame"])
        fig.canvas.draw_idle()

    path_button.on_clicked(toggle_path)
    fig._path_button = path_button

    pause_button = make_button(
        0.27, "Pause", "white", "#F6E8F1", TEXT_COLOR
    )

    def toggle_pause(_event):
        animation = fig._robot_animation

        # Nothing to pause once a run has finished.
        if animation.event_source is None:
            return

        state["paused"] = not state["paused"]

        if state["paused"]:
            animation.pause()
        else:
            animation.resume()

        pause_button.label.set_text("Resume" if state["paused"] else "Pause")
        fig.canvas.draw_idle()

    pause_button.on_clicked(toggle_pause)
    fig._pause_button = pause_button

    graph_button = make_button(
        0.39, "Joint graphs", "white", "#F6E8F1", TEXT_COLOR
    )

    def show_graphs(_event):
        graph_fig = plot_joint_graphs(trajectory)
        graph_fig.show()

    graph_button.on_clicked(show_graphs)
    fig._graph_button = graph_button

    def start_animation():
        fig._robot_animation = FuncAnimation(
            fig,
            update,
            frames=len(trajectory),
            interval=75,
            repeat=False,
            blit=False,
            cache_frame_data=False
        )
        return fig._robot_animation

    # Reset button: put the balls back on the table and replay the mission.
    def reset_and_run(_event):
        nonlocal carried_object

        # The timer no longer exists once a run has finished.
        if fig._robot_animation.event_source is not None:
            fig._robot_animation.event_source.stop()

        carried_object = None
        state["paused"] = False
        pause_button.label.set_text("Pause")
        placed.clear()
        object_positions[:] = pickup_points
        update(0)

        start_animation()
        fig.canvas.draw_idle()

    reset_button = make_button(
        0.51, "Reset & Run", ACCENT_COLOR, "#A0728F", "white"
    )
    reset_button.on_clicked(reset_and_run)
    fig._reset_button = reset_button

    animation = start_animation()

    return animation


# =============================================================================
# MAIN PROGRAM
# =============================================================================

if __name__ == "__main__":

    initial_configuration = [
        INITIAL_EXTENSION,
        INITIAL_BASE_ANGLE,
        INITIAL_SHOULDER_ANGLE,
        INITIAL_ELBOW_ANGLE
    ]

    final_configuration = [1.0, 60.0, 35.0, -50.0]

    print("\nINDUSTRIAL MANIPULATOR - KINEMATICS AND PICK-AND-PLACE")
    print("=" * 65)

    print("\nFORWARD KINEMATICS")
    initial_position = forward_kinematics(initial_configuration)
    print("Initial end-effector XYZ:", initial_position)

    print("\nINVERSE KINEMATICS")
    calculated_configuration = inverse_kinematics(
        initial_position, q4=INITIAL_ELBOW_ANGLE
    )
    print("Calculated configuration:", calculated_configuration)
    print("FK verification:", forward_kinematics(calculated_configuration))

    print("\nJOINT-SPACE TRAJECTORY PLANNING")
    trajectory = plan_joint_trajectory(
        initial_configuration, final_configuration, num_points=100
    )
    print("Trajectory points:", len(trajectory))
    print("Start configuration:", trajectory[0])
    print("End configuration:", trajectory[-1])

    print("\nWORKSPACE ANALYSIS")
    workspace = calculate_workspace(num_samples=3500, seed=42)
    statistics = analyse_workspace(workspace)
    print("Workspace samples:", statistics["sample_count"])
    print("Minimum XYZ:", statistics["minimum"])
    print("Maximum XYZ:", statistics["maximum"])
    print(
        "XYZ ranges:",
        statistics["x_range"],
        statistics["y_range"],
        statistics["z_range"]
    )
    print("Maximum radial reach:", statistics["maximum_radial_reach"])

    print("\nPICK-AND-PLACE TARGET VALIDATION")
    pickup_points, shelf_points = scene_positions()

    for index in range(NUMBER_OF_OBJECTS):
        print(f"{OBJECT_NAMES[index]} -> {SHELF_LABELS[index]}")
        print("Pickup position:", pickup_points[index])
        print("Shelf position:", shelf_points[index])

        inverse_kinematics(pickup_points[index], q4=INITIAL_ELBOW_ANGLE)
        inverse_kinematics(shelf_points[index], q4=INITIAL_ELBOW_ANGLE)

    print("\nShelf orientation:", SHELF_ROTATION_DEG, "degrees")
    print("Red: centre of Shelf A")
    print("Green: corner of Shelf B")
    print("Blue: opposite corner of Shelf C")

    print("\nBUILDING COMPLETE PICK-AND-PLACE MISSION")
    mission_trajectory = build_pick_place_mission()[0]
    print("Mission trajectory points:", len(mission_trajectory))
    print("Pickup and shelf targets generated successfully.")

    print("\nSTARTING PICK-AND-PLACE SIMULATION")
    print("=" * 65)

    robot_animation = display_robot(workspace=workspace)

    plt.show()