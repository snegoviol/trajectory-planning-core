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
# recipes/trajectory-planning/src/trajectory_planning/_core/inverse_kinematics/utils.pyx
# ==================================================================================================

from libc.math cimport sin, cos, atan2, sqrt

# ==================================================================================================

cdef inline void precompute_dh_workspace(
    const double* joint_positions,
    const double* dh_parameters,
    double* dh_workspace,
) noexcept nogil:
    """
    Precompute all necessary Denavit-Hartenberg values for a given configuration.

    For each of the 6 joints, computes trigonometric values and copies constant 
    geometric parameters into a single flat workspace array. This eliminates 
    the need to pass the constant dh_parameters array to downstream kinematic 
    functions, improving cache locality.

    Parameters
    ----------
    joint_positions : pointer to array of shape `(6,)`
        Current joint angles.
    dh_parameters : pointer to array of shape `(6, 3)`
        Constant DH geometric parameters formatted as [a_i, d_i, alpha_i]. 
        Accessed as a flat array using index i * 3 + j.
    dh_workspace : pointer to array of shape `(36,)`
        Pre-allocated output array. For each joint i, stores 
        [sin(theta), cos(theta), a_i, d_i, sin(alpha), cos(alpha)] 
        at indices 6*i to 6*i+5.
    """
    cdef Py_ssize_t i
    cdef double theta, a, d, alpha
    cdef Py_ssize_t idx
    
    for i in range(6):
        theta = joint_positions[i]
        a = dh_parameters[i * 3 + 0]
        d = dh_parameters[i * 3 + 1]
        alpha = dh_parameters[i * 3 + 2]
        
        idx = 6 * i
        dh_workspace[idx + 0] = sin(theta)
        dh_workspace[idx + 1] = cos(theta)
        dh_workspace[idx + 2] = a
        dh_workspace[idx + 3] = d
        dh_workspace[idx + 4] = sin(alpha)
        dh_workspace[idx + 5] = cos(alpha)

# ==================================================================================================

cdef inline void unpack_pose(
    const double* pose_flat,
    double[3][3] R,
    double[3] p,
) noexcept nogil:
    """
    Unpack a flat 16-element SE(3) matrix into a 3x3 rotation matrix and 3x1 position vector.
    
    Parameters
    ----------
    pose_flat : pointer to array of shape `(16,)`
        Row-major 4x4 homogeneous transformation matrix.
    R : 3x3 array
        Output rotation matrix.
    p : 3-element array
        Output position vector.
    """
    cdef Py_ssize_t i, j
    for i in range(3):
        p[i] = pose_flat[4 * i + 3]
        for j in range(3):
            R[i][j] = pose_flat[4 * i + j]

# ==================================================================================================

cdef inline void compute_relative_rotation(
    const double[3][3] R_tar,
    const double[3][3] R_curr,
    double[3][3] R_err,
) noexcept nogil:
    """
    Compute the relative rotation matrix in the base frame: R_err = R_tar * R_curr^T.
    
    Parameters
    ----------
    R_tar : 3x3 array
        Target rotation matrix.
    R_curr : 3x3 array
        Current rotation matrix.
    R_err : 3x3 array
        Output relative rotation matrix.
    """
    cdef Py_ssize_t i, j
    for i in range(3):
        for j in range(3):
            # R_curr^T[j][k] is equivalent to R_curr[k][j]
            R_err[i][j] = R_tar[i][0] * R_curr[j][0] + \
                          R_tar[i][1] * R_curr[j][1] + \
                          R_tar[i][2] * R_curr[j][2]

# ==================================================================================================

cdef inline void rotation_matrix_to_axis_angle(
    const double[3][3] R_err,
    double* axis_angle_out,
) noexcept nogil:
    """
    Compute the rotation vector of a rotation matrix (logarithmic map of SO(3)).

    Parameters
    ----------
    R_err : double[3][3]
        Relative rotation matrix.
    axis_angle_out : double*
        Output of shape `(3,)`: unit axis multiplied by the angle in radians.

    Notes
    -----
    Near the angle `pi` the skew-symmetric part of `R_err` vanishes, so the axis
    is taken from the symmetric part instead.
    """
    cdef double vx = R_err[2][1] - R_err[1][2]
    cdef double vy = R_err[0][2] - R_err[2][0]
    cdef double vz = R_err[1][0] - R_err[0][1]
    cdef double sin_t = 0.5 * sqrt(vx*vx + vy*vy + vz*vz)
    cdef double cos_t = 0.5 * (R_err[0][0] + R_err[1][1] + R_err[2][2] - 1.0)
    cdef double theta = atan2(sin_t, cos_t)
    cdef double scale
    cdef double[3] n
    cdef int i, k = 0

    if cos_t > -0.99:
        scale = 0.5 if sin_t < 1e-9 else theta / (2.0 * sin_t)
        axis_angle_out[0] = scale * vx
        axis_angle_out[1] = scale * vy
        axis_angle_out[2] = scale * vz
        return

    # theta near pi: take the axis from the symmetric part of R
    for i in range(1, 3):
        if R_err[i][i] > R_err[k][k]:
            k = i
    for i in range(3):
        n[i] = 0.5 * (R_err[i][k] + R_err[k][i]) - (cos_t if i == k else 0.0)
    scale = theta / sqrt(n[0]*n[0] + n[1]*n[1] + n[2]*n[2])
    if vx*n[0] + vy*n[1] + vz*n[2] < 0.0:
        scale = -scale
    for i in range(3):
        axis_angle_out[i] = scale * n[i]

# ==================================================================================================

cdef inline void compute_se3_error(
    const double* current_pose_flat,
    const double* target_pose,
    double* pose_error,
) noexcept nogil:
    """
    Compute the 6D pose error between current and target SE(3) transforms.
    
    CRITICAL: The error is computed in the BASE FRAME to perfectly 
    match the base-frame geometric Jacobian used in Damped Least Squares.

    Parameters
    ----------
    current_pose_flat : pointer to array of shape `(16,)`
        Current end-effector pose as a flat array of 16 elements (row-major 4x4).
    target_pose : pointer to array of shape `(16,)`
        Target end-effector pose as a flat array of 16 elements (row-major 4x4).
    pose_error : pointer to array of shape `(6,)`
        Pre-allocated output array for the 6D error vector [e_position, e_orientation].
    """
    cdef double[3][3] R_curr, R_tar, R_err
    cdef double[3] p_curr, p_tar
    cdef Py_ssize_t i
    
    # 1. Unpack both poses
    unpack_pose(current_pose_flat, R_curr, p_curr)
    unpack_pose(target_pose, R_tar, p_tar)
    
    # 2. Position error in BASE frame: e_p = p_tar - p_curr
    for i in range(3):
        pose_error[i] = p_tar[i] - p_curr[i]
        
    # 3. Orientation error in BASE frame
    compute_relative_rotation(R_tar, R_curr, R_err)
    rotation_matrix_to_axis_angle(R_err, &pose_error[3])

# ==================================================================================================
