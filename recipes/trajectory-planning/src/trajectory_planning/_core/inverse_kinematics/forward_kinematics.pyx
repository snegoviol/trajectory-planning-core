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
# recipes/trajectory-planning/src/trajectory_planning/_core/inverse_kinematics/forward_kinematics.pyx
# ==================================================================================================

cdef void compute_forward_kinematics(
    const double* dh_workspace,
    double* current_pose_flat,
) noexcept nogil:
    """
    Compute the forward kinematics of a 6-DOF serial manipulator.

    Calculates the homogeneous transformation matrix T in SE(3) of the 
    end-effector relative to the base frame by sequentially multiplying the 
    Denavit-Hartenberg transformation matrices of all 6 joints.

    Parameters
    ----------
    dh_workspace : pointer to array of shape `(36,)`
        Pre-allocated array containing precomputed values 
        [sin(theta), cos(theta), a, d, sin(alpha), cos(alpha)] for each joint.
    current_pose_flat : pointer to array of shape `(16,)`
        Pre-allocated output array to store the resulting 
        4x4 homogeneous transformation matrix in row-major order.
    """
    cdef Py_ssize_t i
    cdef double st, ct, a, d, sa, ca
    
    # Accumulator for the 4x4 transformation matrix (initialized to Identity)
    cdef double T00 = 1.0, T01 = 0.0, T02 = 0.0, T03 = 0.0
    cdef double T10 = 0.0, T11 = 1.0, T12 = 0.0, T13 = 0.0
    cdef double T20 = 0.0, T21 = 0.0, T22 = 1.0, T23 = 0.0
    
    # Temporary variables for the new transformation matrix
    cdef double T_new_00, T_new_01, T_new_02, T_new_03
    cdef double T_new_10, T_new_11, T_new_12, T_new_13
    cdef double T_new_20, T_new_21, T_new_22, T_new_23

    # Iterate over all 6 joints, accumulating the transformation
    for i in range(6):
        # Extract all needed DH parameters sequentially from the workspace array
        st = dh_workspace[6 * i]      # sin(theta_i)
        ct = dh_workspace[6 * i + 1]  # cos(theta_i)
        a  = dh_workspace[6 * i + 2]  # link length a_i
        d  = dh_workspace[6 * i + 3]  # link offset d_i
        sa = dh_workspace[6 * i + 4]  # sin(alpha_i)
        ca = dh_workspace[6 * i + 5]  # cos(alpha_i)
        
        # Optimized 4x4 matrix multiplication: T_new = T * T_i
        # where T is the accumulated transformation and T_i is the current joint transform
        
        # Row 0 of the new transformation matrix
        T_new_00 = T00 * ct + T01 * st
        T_new_01 = T00 * (-st * ca) + T01 * (ct * ca) + T02 * sa
        T_new_02 = T00 * (st * sa) + T01 * (-ct * sa) + T02 * ca
        T_new_03 = T00 * (a * ct) + T01 * (a * st) + T02 * d + T03
        
        # Row 1 of the new transformation matrix
        T_new_10 = T10 * ct + T11 * st
        T_new_11 = T10 * (-st * ca) + T11 * (ct * ca) + T12 * sa
        T_new_12 = T10 * (st * sa) + T11 * (-ct * sa) + T12 * ca
        T_new_13 = T10 * (a * ct) + T11 * (a * st) + T12 * d + T13
        
        # Row 2 of the new transformation matrix
        T_new_20 = T20 * ct + T21 * st
        T_new_21 = T20 * (-st * ca) + T21 * (ct * ca) + T22 * sa
        T_new_22 = T20 * (st * sa) + T21 * (-ct * sa) + T22 * ca
        T_new_23 = T20 * (a * ct) + T21 * (a * st) + T22 * d + T23
        
        # Update the accumulator with the new transformation
        T00 = T_new_00; T01 = T_new_01; T02 = T_new_02; T03 = T_new_03
        T10 = T_new_10; T11 = T_new_11; T12 = T_new_12; T13 = T_new_13
        T20 = T_new_20; T21 = T_new_21; T22 = T_new_22; T23 = T_new_23

    # Write the final 4x4 transformation matrix to the flat output array (row-major order)
    # Row 0
    current_pose_flat[0] = T00
    current_pose_flat[1] = T01
    current_pose_flat[2] = T02
    current_pose_flat[3] = T03
    
    # Row 1
    current_pose_flat[4] = T10
    current_pose_flat[5] = T11
    current_pose_flat[6] = T12
    current_pose_flat[7] = T13
    
    # Row 2
    current_pose_flat[8] = T20
    current_pose_flat[9] = T21
    current_pose_flat[10] = T22
    current_pose_flat[11] = T23
    
    # Row 3 (always [0, 0, 0, 1] for homogeneous transformation)
    current_pose_flat[12] = 0.0
    current_pose_flat[13] = 0.0
    current_pose_flat[14] = 0.0
    current_pose_flat[15] = 1.0

# ==================================================================================================
