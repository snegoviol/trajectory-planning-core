# ==================================================================================================
# 
# Copyright (c) 2026 Ilya Snegov
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
# http://www.apache.org/licenses/LICENSE-2.0
# 
# ==================================================================================================
# recipes/trajectory-planning/src/trajectory_planning/__init__.py
# ==================================================================================================
"""
High-level Python API for the Trajectory Planning Core library.

This module serves as the public entry point of the `trajectory_planning`
package. It exposes a single orchestrating function, `plan_trajectory`,
which drives the complete planning pipeline for a 6-DOF serial robotic
manipulator: from inverse kinematics resolution, through smooth kinematic
interpolation, to iterative kinodynamic time scaling until all physical
constraints are strictly satisfied.

The underlying numerical kernels are implemented in Cython and execute
entirely without the Python Global Interpreter Lock (`nogil`), with the
inverse dynamics stage parallelized across trajectory nodes via OpenMP.
All inputs are rigorously validated at the Python boundary before any
C-level computation begins, preventing silent numerical failures inside
the solver.

Notes
-----
**Pipeline overview**

The planning procedure consists of three sequential stages:

1. **Input validation.** The raw Python arguments are wrapped into a
   `TrajectoryPlanningInput` dataclass, which enforces strict
   type, shape, contiguity, finiteness, and physical correctness checks
   (e.g., SE(3) orthogonality, positive-definite inertia tensors
   satisfying the triangle inequality, strictly positive masses).

2. **Inverse kinematics.** A Damped Least Squares (Levenberg-Marquardt)
   solver computes the target joint configuration that achieves the
   desired end-effector pose, using a base-frame geometric Jacobian and
   a position and SO(3) logarithm error. Joint position limits are enforced
   by `2 pi` shifts or clamping at every iteration.

3. **Kinodynamic trajectory scaling.** A quintic polynomial generates a
   C^2-continuous path between the initial and target configurations.
   The duration is first raised to the exact velocity and acceleration
   bound. An O(n) Recursive Newton-Euler Algorithm evaluates the required
   joint torques at every discrete time node in parallel. If any
   kinodynamic constraint is violated, the trajectory duration is
   iteratively rescaled using the physical relation 
   `T_new = T_old * sqrt(violation_ratio) * safety_margin`
   until all constraints are satisfied.

**Public API**

The module re-exports the following symbols for convenience:

- `plan_trajectory` — the main planning function.
- `TrajectoryPlanningInput` — validated container for all planning
  inputs (robot geometry, dynamics, constraints, and solver hyperparameters).
- `Trajectory` — structured output holding the time grid together
  with the discretized joint positions, velocities, accelerations, and
  torques.

Example
-------
```python
import numpy as np
from trajectory_planning import plan_trajectory

# 1. Define robot configuration (6-DOF manipulator, e.g., UR5)
num_joints = 6

# Initial joint configuration [rad]
initial_joint_positions = np.zeros(num_joints, dtype=np.float64)

# Target end-effector pose SE(3) - 40cm forward, 30cm right, 60cm up
target_pose = np.eye(4, dtype=np.float64)
target_pose[0, 3] = 0.4  # X
target_pose[1, 3] = 0.3  # Y
target_pose[2, 3] = 0.6  # Z

# Denavit-Hartenberg parameters [a_i, d_i, alpha_i] for each joint
dh_parameters = np.array([
   [0.0,     0.089,  np.pi/2],
   [-0.425,  0.0,    0.0],
   [-0.392,  0.0,    0.0],
   [0.0,     0.109,  np.pi/2],
   [0.0,     0.095, -np.pi/2],
   [0.0,     0.082,  0.0],
], dtype=np.float64)

# Joint constraints: [pos_min, pos_max, vel_min, vel_max,
#                     acc_min, acc_max, tau_min, tau_max]
constraints = np.array([
   [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -150.0, 150.0],
   [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -150.0, 150.0],
   [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -150.0, 150.0],
   [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -28.0,  28.0],
   [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -28.0,  28.0],
   [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -28.0,  28.0],
], dtype=np.float64)

# Link masses [kg]
# masses = np.array([3.700, 8.393, 2.275, 1.219, 1.219, 0.188], dtype=np.float64)

# Centers of mass in local frames [m]
centers_of_mass = np.zeros((num_joints, 3), dtype=np.float64)
centers_of_mass[1] = [-0.2125, 0.0, 0.1360]
centers_of_mass[2] = [-0.1961, 0.0, 0.0165]
centers_of_mass[5] = [ 0.0000, 0.0,-0.0152]

# Inertia tensors [kg·m^2] - diagonal matrices in local frames
inertia_tensors = np.zeros((num_joints, 3, 3), dtype=np.float64)
inertia_tensors[0] = np.diag([0.01497, 0.01497, 0.01041])
inertia_tensors[1] = np.diag([0.13389, 0.13389, 0.01511])
inertia_tensors[2] = np.diag([0.03122, 0.03122, 0.00410])
inertia_tensors[3] = np.diag([0.00201, 0.00201, 0.00219])
inertia_tensors[4] = np.diag([0.00183, 0.00183, 0.00219])
inertia_tensors[5] = np.diag([8.06e-5, 8.06e-5, 1.32e-4])

# Gravity vector [m/s^2]
gravity = np.array([0.0, 0.0, -9.81], dtype=np.float64)

# 2. Configure solver parameters
trajectory_duration = 2.0       # Initial guess [s]
num_trajectory_steps = 100      # Discrete time nodes
ik_max_iterations = 500         # IK solver limit
ik_tolerance = 1e-6             # IK convergence threshold
ik_damping = 0.1                # DLS damping factor
max_scaling_iterations = 50     # Time scaling limit
scaling_safety_margin = 1.1     # Safety factor

# 3. Plan the trajectory
try:
   result = plan_trajectory(
      initial_joint_positions=initial_joint_positions,
      target_pose=target_pose,
      dh_parameters=dh_parameters,
      constraints=constraints,
      masses=masses,
      centers_of_mass=centers_of_mass,
      inertia_tensors=inertia_tensors,
      gravity=gravity,
      trajectory_duration=trajectory_duration,
      num_trajectory_steps=num_trajectory_steps,
      ik_max_iterations=ik_max_iterations,
      ik_tolerance=ik_tolerance,
      ik_damping=ik_damping,
      max_scaling_iterations=max_scaling_iterations,
      scaling_safety_margin=scaling_safety_margin,
   )

   # 4. Access the planned trajectory
   print(f"Trajectory duration: {result.time[-1]:.2f} s")
   print(f"Time nodes: {len(result.time)}")
   print(f"Max joint velocity: {np.max(np.abs(result.velocities)):.3f} rad/s")
   print(f"Max joint torque: {np.max(np.abs(result.torques)):.2f} N·m")
   print(f"Final joint positions: {result.positions[-1]}")

except ValueError as e:
   print(f"Planning failed: {e}")
```
"""

from .types import TrajectoryPlanningInput, Trajectory
from ._core_wrapper import plan_trajectory

# ==================================================================================================
