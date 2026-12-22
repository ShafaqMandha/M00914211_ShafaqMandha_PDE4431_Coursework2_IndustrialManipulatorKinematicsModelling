
# PRRR Industrial Manipulator – Kinematics and Pick-and-Place Simulation

**Author:** Shafaq Mandha  
**MISIS ID:** M00914211  
**University:** Middlesex University Dubai  
**Module:** PDE4431 – Robot Manipulation  
**Coursework:** Coursework 2  
**Robot Configuration:** PRRR (Prismatic–Revolute–Revolute–Revolute)

---

## 1. Project Overview

This project presents the kinematic modelling, trajectory planning, workspace analysis, and pick-and-place simulation of a four-joint PRRR industrial manipulator.

The manipulator consists of one prismatic joint and three revolute joints. The system is implemented in Python using NumPy and Matplotlib, with an interactive 3D visualisation of the robot, its workcell, and its pick-and-place operation.

The project applies Denavit–Hartenberg (DH) parameters, forward and inverse kinematics, joint-space and Cartesian trajectory planning, and workspace analysis to an industrial robotic manipulation task.

## 2. Project Demonstration Video

The following video demonstrates the PRRR industrial manipulator simulation, including the robot configuration, workcell, trajectory planning, and pick-and-place operation.

[![PRRR Industrial Manipulator Demonstration](https://img.youtube.com/vi/fkeJGAKNWw8/maxresdefault.jpg)](https://youtu.be/fkeJGAKNWw8)

**[▶ Watch the Full Project Demonstration on YouTube](https://youtu.be/fkeJGAKNWw8)**

---

## 3. Robot Configuration

The robot uses a PRRR joint configuration:

| Joint | Type | Description |
|---|---|---|
| J1 | Prismatic | Vertical linear movement |
| J2 | Revolute | Base rotation |
| J3 | Revolute | Shoulder rotation |
| J4 | Revolute | Elbow rotation |

### Link Dimensions

| Parameter | Value |
|---|---:|
| J1 maximum travel | 1.20 m |
| J2 link length | 0.00 m |
| J3 link length | 0.50 m |
| J4 link length | 0.40 m |

### Joint Limits

| Joint | Minimum | Maximum |
|---|---:|---:|
| J1 | 0.00 m | 1.20 m |
| J2 | -180° | 180° |
| J3 | -90° | 90° |
| J4 | -135° | 135° |

## 4. Denavit–Hartenberg Parameters

The standard Denavit–Hartenberg convention is used to represent the robot's joint and link transformations.

| Joint | θ | d | a | α |
|---|---|---|---|---|
| J1 | 0° | q1 | 0 | 0° |
| J2 | q2 | 0 | 0 | 90° |
| J3 | q3 | 0 | 0.50 m | 0° |
| J4 | q4 | 0 | 0.40 m | 0° |

The joint variables are represented by:

- q1: Prismatic displacement.
- q2: Base rotation.
- q3: Shoulder rotation.
- q4: Elbow rotation.

### DH Coordinate Frames

![DH Coordinate Frames](images/dh_frames.png)

## 5. Implemented Features

### Forward Kinematics

- Implements the DH homogeneous transformation matrix.
- Calculates transformations between consecutive coordinate frames.
- Determines the end-effector position and orientation.

### Inverse Kinematics

- Calculates joint configurations for specified end-effector targets.
- Uses a numerical shoulder-angle candidate search with a fixed elbow angle.
- Verifies the resulting configuration using forward kinematics.

### Joint Limits and Configuration Validation

- Checks joint values against their defined limits.
- Validates robot configurations before trajectory execution.

### Trajectory Planning

- Implements quintic smoothstep interpolation for smooth joint-space movement.
- Generates joint-space trajectories between configurations.
- Supports Cartesian path planning and conversion into joint-space trajectories.

### Workspace Analysis

- Samples the robot's reachable configurations.
- Analyses the resulting workspace positions.
- Provides a visual representation of the robot's working envelope.

### Pick-and-Place Simulation

- Simulates the transfer of three objects from a table to a multi-level shelf.
- Uses separate shelf levels and object placement positions.
- Visualises the pick-and-place sequence through an animation.

## 6. Simulation Visualisations

### Robot Overview

The complete robot and workcell, including the table, shelf, and objects.

![Robot Overview](images/robot_overview.png)

### Robot Working Envelope

Visual representation of the manipulator's working envelope.

![Robot Working Envelope](images/robot_workenverlop.png)

### Trajectory Path

Visualisation of the planned trajectory followed by the manipulator.

![Trajectory Path](images/trajectory_path.png)

### Joint Trajectories

Joint-space trajectory plots showing the movement of the robot joints during the planned motion.

![Joint Trajectories](images/joint_trajectories.png)

### Pick-and-Place Animation

The animated pick-and-place operation demonstrates the manipulator transferring the objects from the table to their designated shelf positions.

![Pick and Place Simulation](images/pick_and_place.gif)

## 7. Interactive Simulation Controls

| Control | Function |
|---|---|
| Show Envelope | Displays the working-envelope visualisation |
| Show Trajectory | Displays the planned trajectory |
| Pause | Pauses or resumes the animation |
| Joint Graphs | Opens the joint trajectory plots |
| Reset & Run | Resets and runs the animation again |

## 8. Project Structure

```text
M00914211_ShafaqMandha_PDE4431_CW2/
│
├── images/
│   ├── dh_frames.png
│   ├── joint_trajectories.png
│   ├── pick_and_place.gif
│   ├── robot_overview.png
│   ├── robot_workenverlop.png
│   └── trajectory_path.png
│
├── main/
│   ├── __init__.py
│   └── prrr_robot.py
│
├── tests/
│   ├── test_forward_kinematics.py
│   ├── test_inverse_kinematics.py
│   ├── test_joint_limits.py
│   ├── test_robot_configuration.py
│   ├── test_trajectory.py
│   └── test_workspace.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

Python cache directories and pytest cache files are excluded because they are generated automatically.

## 9. Installation and Requirements

### Prerequisites

- Python 3.10 or later
- pip

### Install Dependencies

From the project root, run:

```bash
pip install -r requirements.txt
```

The project uses:

- **NumPy** – numerical calculations and matrix transformations.
- **Matplotlib** – 3D visualisation, plotting, and animation.
- **Pytest** – automated testing.

## 10. Running the Simulation

From the project root, execute:

```bash
python main/prrr_robot.py
```

This runs the manipulator simulation and displays the interactive visualisation.

## 11. Running the Tests

Run the complete test suite from the project root:

```bash
python -m pytest tests/ -v
```

The tests cover:

| Test File | Testing Area |
|---|---|
| `test_forward_kinematics.py` | Forward kinematics calculations |
| `test_inverse_kinematics.py` | Inverse kinematics calculations |
| `test_joint_limits.py` | Joint-limit validation |
| `test_robot_configuration.py` | Robot configuration |
| `test_trajectory.py` | Trajectory planning |
| `test_workspace.py` | Workspace calculations |

## 12. Conclusion

This coursework demonstrates the application of robotic kinematics and trajectory planning to a four-joint PRRR industrial manipulator.

The implementation combines DH modelling, forward and inverse kinematics, joint-limit validation, trajectory generation, workspace analysis, and an animated pick-and-place task within an interactive Python simulation.

The project provides a practical demonstration of the mathematical and computational principles involved in industrial robotic manipulation.

---

**PDE4431 – Robot Manipulation | Coursework 2**  
**Shafaq Mandha | M00914211**
