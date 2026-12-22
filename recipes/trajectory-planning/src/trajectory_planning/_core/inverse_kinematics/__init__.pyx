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
# recipes/trajectory-planning/src/trajectory_planning/_core/inverse_kinematics/__init__.pyx
# ==================================================================================================

cdef double TWO_PI = 6.283185307179586

from .forward_kinematics cimport compute_forward_kinematics
from .jacobian cimport compute_jacobian
from .damped_least_squares cimport compute_damped_least_squares
from .utils cimport compute_se3_error, precompute_dh_workspace

# ==================================================================================================

cdef int compute_inverse_kinematics(
    const double* initial_joint_positions,
    const double* target_pose,
    const double* dh_parameters,
    const double* constraints,
    double tolerance,
    double damping,
    int max_iterations,
    double* joint_positions,
) noexcept nogil:
    """
    Solve inverse kinematics using the Damped Least Squares (Levenberg-Marquardt) method.

    Iteratively computes the joint configuration that achieves the desired 
    end-effector pose in SE(3). At each iteration, the algorithm linearizes 
    the forward kinematics around the current configuration and solves the 
    damped normal equations:
    
    delta_q = J^T (J J^T + lambda^2 I)^{-1} e
    
    where J is the geometric Jacobian, lambda is the damping factor, and 
    e is the 6D pose error: the position difference and the SO(3)
    logarithm of the relative rotation.

    A joint angle that leaves its limits is shifted by `2 pi` if the shifted
    value is admissible, and is clamped otherwise.

    Parameters
    ----------
    initial_joint_positions : pointer to array of shape `(6,)`
        Initial guess for the joint configuration.
    target_pose : pointer to array of shape `(16,)`
        Desired end-effector homogeneous transformation matrix of shape `(4, 4)` 
        stored in row-major flat order.
    dh_parameters : pointer to array of shape `(18,)`
        Denavit-Hartenberg parameters of shape `(6, 3)` formatted as 
        `[a_i, d_i, alpha_i]` for each joint, stored in flat order.
    constraints : pointer to array of shape `(48,)`
        Joint physical limits of shape `(6, 8)` used to clamp the solution 
        within valid position bounds, stored in flat order.
    tolerance : double
        Convergence threshold for the Euclidean norm of the pose error, which
        mixes position and orientation units.
    damping : double
        Damping factor (lambda) for the least-squares solver. Larger values 
        improve stability near singularities at the cost of convergence speed.
    max_iterations : int
        Maximum number of iterations allowed before termination.
    joint_positions : pointer to array of shape `(6,)`
        Pre-allocated output array for the computed joint configuration. 
        Initialized with `initial_joint_positions`.

    Returns
    -------
    int
        Status code. Returns `0` if the solver converged within `tolerance`, 
        or `1` if the maximum number of iterations was reached without convergence.
    """
    cdef int iteration
    cdef int status = 1
    cdef double error_norm
    cdef Py_ssize_t i
    
    cdef double[16] current_pose_flat
    cdef double[6] pose_error
    cdef double[36] jacobian_flat  # 6x6 matrix for 6-DOF
    cdef double[6] delta_q
    
    # DH parameters precomputation workspace (6 joints x 6 params per joint)
    cdef double[36] dh_workspace
    
    # Initialize output with the initial guess
    for i in range(6):
        joint_positions[i] = initial_joint_positions[i]
    
    for iteration in range(max_iterations + 1):
        # 1. Precompute DH transformation parameters (sin/cos of joint angles)
        precompute_dh_workspace(joint_positions, dh_parameters, dh_workspace)
        
        # 2. Forward kinematics: compute current end-effector pose
        compute_forward_kinematics(dh_workspace, current_pose_flat)
        
        # 3. Compute pose error in the base frame: position difference and
        #    SO(3) logarithm of the relative rotation
        compute_se3_error(current_pose_flat, target_pose, pose_error)
        
        # 4. Check convergence (squared norm to avoid expensive sqrt)
        error_norm = 0.0
        for i in range(6):
            error_norm += pose_error[i] * pose_error[i]
        
        if error_norm < tolerance * tolerance:
            status = 0
            break
        
        if iteration == max_iterations:
            # The error of the last update has just been checked. Stop here, so that
            # no further update is made.
            break

        # 5. Compute geometric Jacobian
        compute_jacobian(dh_workspace, jacobian_flat)
        
        # 6. Solve damped least squares: delta_q = J^T (J J^T + lambda^2 I)^{-1} e
        compute_damped_least_squares(jacobian_flat, pose_error, damping, delta_q)
        
        # 7. Update joint configuration and keep it within the position limits
        for i in range(6):
            joint_positions[i] += delta_q[i]
            
            # Position bounds use flat indexing of the 6x8 constraints array:
            # index 0 is pos_min and index 1 is pos_max.
            # First, shift the angle by a full turn if an equivalent angle exists
            # inside the limits, since it is better than clamping.
            if (joint_positions[i] > constraints[i * 8 + 1]
                    and joint_positions[i] - TWO_PI >= constraints[i * 8 + 0]):
                joint_positions[i] -= TWO_PI
            elif (joint_positions[i] < constraints[i * 8 + 0]
                    and joint_positions[i] + TWO_PI <= constraints[i * 8 + 1]):
                joint_positions[i] += TWO_PI

            # Then clamp whatever is still outside the limits.
            if joint_positions[i] < constraints[i * 8 + 0]:
                joint_positions[i] = constraints[i * 8 + 0]
            elif joint_positions[i] > constraints[i * 8 + 1]:
                joint_positions[i] = constraints[i * 8 + 1]
    
    return status

# ==================================================================================================
