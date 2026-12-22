
# PRRR Industrial Manipulator – Kinematics and Pick-and-Place Simulation

**Author:** Shafaq Mandha  
**MISIS:** M00914211  
**University:** Middlesex University Dubai  
**Module:** PDE4431 – Robot Manipulation  
**Coursework:** Coursework 2  
**Robot Configuration:** PRRR (Prismatic–Revolute–Revolute–Revolute)

---

## 1. Project Overview

This project develops and simulates a four-degree-of-freedom PRRR industrial manipulator using Python.

The manipulator demonstrates robot kinematics, joint-space and Cartesian trajectory planning, workspace analysis, and an animated pick-and-place operation.

The simulated workcell consists of a robot, a wooden worktable with three object pickup positions, and a rotated open-front bookshelf with three vertically arranged shelf levels.

The robot transfers three objects from the worktable to separate shelf levels and returns to its Home position between operations.

## 2. Robot Configuration

The manipulator consists of four joints:

| Joint | Type | Function |
|---|---|---|
| J1 | Prismatic | Vertical lift |
| J2 | Revolute | Base rotation |
| J3 | Revolute | Shoulder rotation |
| J4 | Revolute | Elbow rotation |

### Denavit–Hartenberg Parameters

The robot uses the standard Denavit–Hartenberg convention.

| Joint | Type | θ (degrees) | d (m) | a (m) | α (degrees) |
|---|---|---:|---:|---:|---:|
| J1 | Prismatic | 0 | q1 | 0 | 0 |
| J2 | Revolute | q2 | 0 | 0 | 90 |
| J3 | Revolute | q3 | 0 | 0.50 | 0 |
| J4 | Revolute | q4 | 0 | 0.40 | 0 |

The first joint provides vertical prismatic displacement, while the remaining three joints provide rotational movement.

### Link Dimensions

- Link 1: 1.20 m maximum prismatic travel
- Link 2: 0 m
- Link 3: 0.50 m
- Link 4: 0.40 m

### Joint Limits

| Joint | Minimum | Maximum |
|---|---:|---:|
| J1 | 0 m | 1.20 m |
| J2 | -180° | 180° |
| J3 | -90° | 90° |
| J4 | -135° | 135° |

## 3. Implemented Features

### 3.1 Forward Kinematics

The forward kinematics implementation calculates the end-effector position using homogeneous transformation matrices.

Individual DH transformations are calculated and combined to obtain the final transformation matrix.

### 3.2 Inverse Kinematics

The inverse kinematics function calculates a valid joint configuration for a specified Cartesian target.

The implementation searches through candidate shoulder angles while maintaining the selected elbow angle and checking joint limits. The resulting configuration is verified using forward kinematics.

### 3.3 Joint Limits and Validation

All four joint variables are checked against their defined limits.

Invalid configurations, non-finite values and incorrectly sized joint vectors are rejected.

### 3.4 Trajectory Planning

Two trajectory-planning approaches are implemented:

- **Joint-space trajectory planning:** Generates smooth transitions between two joint configurations.
- **Cartesian trajectory planning:** Generates interpolated XYZ waypoints and converts them into joint configurations through inverse kinematics.

Quintic smoothstep interpolation is used to provide smooth trajectory progression.

### 3.5 Workspace Analysis

Random valid joint configurations are sampled to estimate the robot's reachable workspace.

The analysis calculates:

- Minimum and maximum XYZ coordinates.
- Workspace range along each Cartesian axis.
- Maximum radial reach.
- Number of sampled configurations.

A wireframe workspace-envelope visualisation is also available in the simulation.

### 3.6 Interactive 3D Visualisation

The simulation uses Matplotlib to display the robot and its surrounding workcell.

The visualisation includes:

- Four-link PRRR manipulator.
- Colour-coded robot links.
- Coordinate-frame axes.
- Wooden worktable.
- Three pickup positions.
- Rotated, open-front bookshelf.
- Three separate shelf levels.
- Live joint configuration and end-effector information.

### 3.7 Animated Pick-and-Place Operation

The robot performs the following sequence:

1. Move to the Home position.
2. Approach and pick up the red object.
3. Transfer the red object to the centre of Shelf A.
4. Return Home.
5. Pick up the green object and place it at a corner of Shelf B.
6. Return Home.
7. Pick up the blue object and place it at the opposite corner of Shelf C.
8. Return Home.

Each object is animated as it follows the end-effector during transfer.

## 4. Simulation Controls

| Control | Function |
|---|---|
| Show envelope | Displays the workspace-envelope wireframe |
| Show trajectory | Displays the planned and travelled end-effector path |
| Pause | Pauses or resumes the animation |
| Joint graphs | Displays the four joint trajectories |
| Reset & Run | Resets the objects and restarts the mission |

## 5. Repository Structure

```text
M00914211_ShafaqMandha_PDE4431_CW2/
│
├── main/
│   ├── __init__.py
│   └── PRRR_ROBOT.py
│
├── tests/
│   ├── test_forward_kinematics.py
│   ├── test_inverse_kinematics.py
│   ├── test_joint_limits.py
│   ├── test_trajectory.py
│   └── test_robot_configuration.py
│
├── images/
│   ├── robot_overview.png
│   ├── dh_frames.png
│   ├── pick_and_place_start.png
│   ├── pick_and_place_middle.png
│   ├── pick_and_place_complete.png
│   ├── working_envelope.png
│   ├── trajectory_path.png
│   ├── joint_trajectories.png
│   ├── workspace_analysis.png
│   └── terminal_validation.png
│
├── results/
│
├── README.md
├── requirements.txt
├── LICENSE
└── .gitignore
```

## 6. Installation and Dependencies

Python 3 is required.

Install the project dependencies using:

```bash
pip install -r requirements.txt
```

The project uses:

- **NumPy** – numerical calculations and matrix operations.
- **Matplotlib** – robot visualisation, plotting and animation.
- **Pytest** – automated testing.

## 7. Running the Simulation

From the repository root, execute:

```bash
python main/PRRR_ROBOT.py
```

The program prints the forward-kinematics result, inverse-kinematics verification, trajectory information, workspace statistics and pick-and-place target positions before launching the interactive simulation.

## 8. Running the Tests

Run the automated test suite from the repository root:

```bash
python -m pytest tests/ -v
```

The tests are intended to validate the robot's kinematics, joint limits, trajectory planning and configuration handling.

## 9. Simulation Results

### Overall Robot and Workcell

![PRRR Robot Overview](images/robot_overview.png)

### DH Coordinate Frames

![DH Coordinate Frames](images/dh_frames.png)

### Pick-and-Place Operation

| Initial Workcell | Object Transfer | Completed Placement |
|---|---|---|
| ![Initial workcell](images/pick_and_place_start.png) | ![Object transfer](images/pick_and_place_middle.png) | ![Completed placement](images/pick_and_place_complete.png) |

### Workspace Envelope

![Workspace Envelope](images/working_envelope.png)

### End-Effector Trajectory

![End Effector Trajectory](images/trajectory_path.png)

### Joint Trajectories

![Joint Trajectories](images/joint_trajectories.png)

### Workspace and Target Validation

![Workspace Analysis](images/workspace_analysis.png)

![Target Validation](images/terminal_validation.png)

## 10. Conclusion

This coursework demonstrates the modelling and simulation of a four-joint PRRR industrial manipulator.

The implementation combines DH-based forward kinematics, inverse kinematics, joint-limit validation, trajectory planning, workspace analysis and interactive 3D visualisation.

The final workcell demonstrates a multi-object pick-and-place task in which the robot transfers objects from a worktable to three different shelf levels while returning to its Home position between operations.

---

**Author:** Shafaq Mandha  
**Module:** PDE4431 – Robot Manipulation  
**Coursework:** Coursework 2
