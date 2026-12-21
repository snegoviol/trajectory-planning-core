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
# recipes/trajectory-planning/src/trajectory_planning/_core_wrapper.pyx
# ==================================================================================================

import numpy as np
from .types import TrajectoryPlanningInput, Trajectory
from ._core.inverse_kinematics cimport compute_inverse_kinematics
from ._core.kinodynamic_trajectory cimport compute_kinodynamic_trajectory

# ==================================================================================================

def plan_trajectory(
    initial_joint_positions,
    target_pose,
    dh_parameters,
    constraints,
    masses,
    centers_of_mass,
    inertia_tensors,
    gravity,
    trajectory_duration,
    num_trajectory_steps,
    ik_max_iterations,
    ik_tolerance,
    ik_damping,
    max_scaling_iterations,
    scaling_safety_margin,
):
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
        Initial joint configuration of shape `(6,)`, dtype `float64`.
    target_pose : np.ndarray
        Desired end-effector homogeneous transformation matrix SE(3) of shape `(4, 4)`, dtype `float64`.
    dh_parameters : np.ndarray
        Denavit-Hartenberg parameters of shape `(6, 3)`, dtype `float64`.
    constraints : np.ndarray
        Physical limits for all joints of shape `(6, 8)`, dtype `float64`.
    masses : np.ndarray
        Link masses of shape `(6,)`, dtype `float64`.
    centers_of_mass : np.ndarray
        Link centers of mass of shape `(6, 3)`, dtype `float64`.
    inertia_tensors : np.ndarray
        Link inertia tensors of shape `(6, 3, 3)`, dtype `float64`.
    gravity : np.ndarray
        Gravity vector in the base coordinate frame of shape `(3,)`, dtype `float64`.
    trajectory_duration : float
        Lower bound of the total trajectory duration in seconds (must be `> 0`).
        The planner may only increase it.
    num_trajectory_steps : int
        Number of discrete time steps in the trajectory (must be `>= 1`).
    ik_max_iterations : int
        Maximum number of iterations for the inverse kinematics solver (must be `>= 1`).
    ik_tolerance : float
        Convergence tolerance for the inverse kinematics solver (must be `> 0`).
    ik_damping : float
        Damping factor for the inverse kinematics solver (must be `> 0`).
    max_scaling_iterations : int
        Maximum number of kinodynamic scaling iterations allowed (must be `>= 1`).
    scaling_safety_margin : float
        Multiplicative safety factor applied at each scaling step
        (must be `>= 1.0`).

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
        fails to converge, if the trajectory is infeasible at any duration, or if
        no feasible duration is found within `max_scaling_iterations`.
    """
    # ----------------------------------------------------------------------------------------------
    # Stage 0: Input Validation
    # ----------------------------------------------------------------------------------------------
    input_data = TrajectoryPlanningInput(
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

    # ----------------------------------------------------------------------------------------------
    # Stage 1: Inverse Kinematics
    # ----------------------------------------------------------------------------------------------
    # Create typed memoryviews for zero-copy access to the validated input arrays.
    cdef double[::1] mv_initial = input_data.initial_joint_positions
    cdef double[:, ::1] mv_target = input_data.target_pose
    cdef double[:, ::1] mv_dh = input_data.dh_parameters
    cdef double[:, ::1] mv_constraints = input_data.constraints

    # Extract scalar parameters to C types to avoid GIL acquisition during nogil calls.
    cdef Py_ssize_t c_ik_max_iterations = input_data.ik_max_iterations
    cdef double c_ik_tolerance = input_data.ik_tolerance
    cdef double c_ik_damping = input_data.ik_damping

    # Pre-allocate output array for target joint positions (6-DOF).
    cdef object np_target_joint_positions = np.empty(6, dtype=np.float64)
    cdef double[::1] mv_target_joint_positions = np_target_joint_positions

    cdef int ik_status

    with nogil:
        ik_status = compute_inverse_kinematics(
            &mv_initial[0],
            &mv_target[0, 0],
            &mv_dh[0, 0],
            &mv_constraints[0, 0],
            c_ik_tolerance,
            c_ik_damping,
            c_ik_max_iterations,
            &mv_target_joint_positions[0]
        )

    if ik_status != 0:
        raise ValueError(
            f"Inverse kinematics failed to converge within {c_ik_max_iterations} iterations."
        )

    # ----------------------------------------------------------------------------------------------
    # Stage 2: Kinodynamic Trajectory Scaling
    # ----------------------------------------------------------------------------------------------
    
    # Create typed memoryviews for robot dynamics parameters.
    cdef double[::1] mv_masses = input_data.masses
    cdef double[:, ::1] mv_com = input_data.centers_of_mass
    cdef double[:, :, ::1] mv_inertia = input_data.inertia_tensors
    cdef double[::1] mv_gravity = input_data.gravity

    # Extract scalar parameters to C types.
    cdef double c_trajectory_duration = input_data.trajectory_duration
    cdef Py_ssize_t c_num_steps = input_data.num_trajectory_steps
    cdef Py_ssize_t c_max_scaling_iterations = input_data.max_scaling_iterations
    cdef double c_scaling_safety_margin = input_data.scaling_safety_margin

    cdef Py_ssize_t num_nodes = c_num_steps + 1

    # Pre-allocate output arrays for the trajectory (6-DOF).
    cdef object np_time_grid = np.empty(num_nodes, dtype=np.float64)
    cdef double[::1] mv_time_grid = np_time_grid

    cdef object np_pos = np.empty((num_nodes, 6), dtype=np.float64)
    cdef double[:, ::1] mv_pos = np_pos

    cdef object np_vel = np.empty((num_nodes, 6), dtype=np.float64)
    cdef double[:, ::1] mv_vel = np_vel

    cdef object np_acc = np.empty((num_nodes, 6), dtype=np.float64)
    cdef double[:, ::1] mv_acc = np_acc

    cdef object np_tor = np.empty((num_nodes, 6), dtype=np.float64)
    cdef double[:, ::1] mv_tor = np_tor

    cdef double final_duration = 0.0
    cdef int scaling_status

    with nogil:
        scaling_status = compute_kinodynamic_trajectory(
            &mv_initial[0],
            &mv_target_joint_positions[0],
            &mv_constraints[0, 0],
            &mv_dh[0, 0],
            &mv_masses[0],
            &mv_com[0, 0],
            &mv_inertia[0, 0, 0],
            &mv_gravity[0],
            c_num_steps,
            c_trajectory_duration,
            c_max_scaling_iterations,
            c_scaling_safety_margin,
            &mv_time_grid[0],
            &mv_pos[0, 0],
            &mv_vel[0, 0],
            &mv_acc[0, 0],
            &mv_tor[0, 0],
            &final_duration
        )

    if scaling_status == 2:
        raise ValueError(
            "Trajectory is infeasible at any duration: static torque at an endpoint "
            "exceeds its limit, or motion is required in a direction with a zero limit."
        )

    if scaling_status != 0:
        raise ValueError(
            f"Kinodynamic scaling failed to converge within {c_max_scaling_iterations} iterations."
        )

    # ----------------------------------------------------------------------------------------------
    # Stage 3: Trajectory Construction and Validation 
    # ----------------------------------------------------------------------------------------------
    return Trajectory(
        time=np_time_grid,
        positions=np_pos,
        velocities=np_vel,
        accelerations=np_acc,
        torques=np_tor,
    )

# ==================================================================================================
