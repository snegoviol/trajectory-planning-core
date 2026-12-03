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
# recipes/trajectory-planning/src/trajectory_planning/_core_wrapper.pyi
# ==================================================================================================

import numpy as np
from .types import Trajectory

# ==================================================================================================

def plan_trajectory(
    initial_joint_positions: np.ndarray,
    target_pose: np.ndarray,
    dh_parameters: np.ndarray,
    constraints: np.ndarray,
    masses: np.ndarray,
    centers_of_mass: np.ndarray,
    inertia_tensors: np.ndarray,
    gravity: np.ndarray,
    trajectory_duration: np.ndarray,
    num_trajectory_steps: np.ndarray,
    ik_max_iterations: np.ndarray,
    ik_tolerance: np.ndarray,
    ik_damping: np.ndarray,
    max_scaling_iterations: np.ndarray,
    scaling_safety_margin: np.ndarray,
) -> Trajectory:
    """
    Plan a dynamically feasible trajectory for a 6-DOF robotic limb.

    The planning procedure consists of two main stages:
    1. Inverse kinematics: Determines the target joint configuration.
    2. Kinodynamic trajectory scaling: Iteratively interpolates the path, 
       computes inverse dynamics, and scales the duration until all physical 
       constraints are satisfied.

    Parameters
    ----------
    initial_joint_positions : np.ndarray
        Initial joint configuration of shape `(6,)`, dtype float64.
    target_pose : np.ndarray
        Desired end-effector homogeneous transformation matrix SE(3) of shape `(4, 4)`, dtype float64.
    dh_parameters : np.ndarray
        Denavit-Hartenberg parameters of shape `(6, 3)`, dtype float64.
    constraints : np.ndarray
        Physical limits for all joints of shape `(6, 8)`, dtype float64.
    masses : np.ndarray
        Link masses of shape `(6,)`, dtype float64.
    centers_of_mass : np.ndarray
        Link centers of mass of shape `(6, 3)`, dtype float64.
    inertia_tensors : np.ndarray
        Link inertia tensors of shape `(6, 3, 3)`, dtype float64.
    gravity : np.ndarray
        Gravity vector in the base coordinate frame of shape `(3,)`, dtype float64.
    trajectory_duration : float
        Initial guess for the total trajectory duration in seconds (must be > 0).
    num_trajectory_steps : int
        Number of discrete time steps in the trajectory (must be >= 1).
    ik_max_iterations : int
        Maximum number of iterations for the inverse kinematics solver (must be >= 1).
    ik_tolerance : float
        Convergence tolerance for the inverse kinematics solver (must be > 0).
    ik_damping : float
        Damping factor for the inverse kinematics solver (must be > 0).
    max_scaling_iterations : int
        Maximum number of kinodynamic scaling iterations allowed (must be >= 1).
    scaling_safety_margin : float
        Multiplicative safety factor applied to the scaled duration at each step (must be > 0).

    Returns
    -------
    Trajectory
        The planned trajectory containing the time grid, joint positions,
        velocities, accelerations, and torques.

    Raises
    ------
    TypeError
        If the input arguments or the generated output arrays do not match the 
        expected types or shapes defined in `TrajectoryPlanningInput` or `Trajectory` 
        dataclass validations.
    ValueError
        If the input arguments violate physical or numerical constraints (e.g., 
        invalid SE(3) matrix, negative masses), if the inverse kinematics solver 
        fails to converge, or if the kinodynamic scaling algorithm fails to find 
        a feasible trajectory within `max_scaling_iterations`.
    """
    ...

# ==================================================================================================
