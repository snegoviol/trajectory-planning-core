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
# recipes/trajectory-planning/src/trajectory_planning/_core/inverse_kinematics/jacobian.pyx
# ==================================================================================================

cdef void compute_jacobian(
    const double* dh_workspace,
    double* jacobian,
) noexcept nogil:
    """
    Compute the geometric Jacobian matrix for a 6-DOF manipulator.

    The geometric Jacobian (a 6x6 matrix J) relates joint velocities (q_dot) 
    to the end-effector spatial velocity V = [v; omega]:
    V = J(q) * q_dot
    
    For revolute joints, each column J_i is computed as:
    J_i = [ z_{i-1} x (p_n - p_{i-1}) ; z_{i-1} ]
    
    where z_{i-1} is the rotation axis of joint i in the base frame, 
    p_{i-1} is the position of joint i, and p_n is the end-effector position.

    Parameters
    ----------
    dh_workspace : pointer to array of shape `(36,)`
        Precomputed DH parameters from precompute_dh_workspace.
        Contains [sin(theta), cos(theta), a, d, sin(alpha), cos(alpha)] for each joint.
    jacobian : pointer to array of shape `(36,)`
        Pre-allocated output array for the 6x6 Jacobian matrix 
        stored in row-major order.
    """
    cdef Py_ssize_t i
    cdef double st, ct, a, d, sa, ca
    cdef double* T_prev
    cdef double* T_curr
    
    # We need to store all 7 transforms (T_0^0 to T_0^6) to extract z_{i-1} and p_{i-1}
    # 7 matrices * 16 elements = 112 doubles.
    cdef double[112] T_all
    
    # Initialize T_0^0 to Identity at index 0
    T_all[0] = 1.0; T_all[1] = 0.0; T_all[2] = 0.0; T_all[3] = 0.0
    T_all[4] = 0.0; T_all[5] = 1.0; T_all[6] = 0.0; T_all[7] = 0.0
    T_all[8] = 0.0; T_all[9] = 0.0; T_all[10]= 1.0; T_all[11]= 0.0
    T_all[12]= 0.0; T_all[13]= 0.0; T_all[14]= 0.0; T_all[15]= 1.0
    
    cdef double T_new_00, T_new_01, T_new_02, T_new_03
    cdef double T_new_10, T_new_11, T_new_12, T_new_13
    cdef double T_new_20, T_new_21, T_new_22, T_new_23
    
    for i in range(6):
        st = dh_workspace[6 * i]
        ct = dh_workspace[6 * i + 1]
        a  = dh_workspace[6 * i + 2]
        d  = dh_workspace[6 * i + 3]
        sa = dh_workspace[6 * i + 4]
        ca = dh_workspace[6 * i + 5]
        
        # Get previous transform T_0^{i-1}
        T_prev = &T_all[i * 16]
        
        # T_0^i = T_0^{i-1} * T_i (where T_i is the DH transform for joint i)
        T_new_00 = T_prev[0]*ct + T_prev[1]*st + T_prev[2]*0.0
        T_new_01 = T_prev[0]*(-st*ca) + T_prev[1]*(ct*ca) + T_prev[2]*sa
        T_new_02 = T_prev[0]*(st*sa) + T_prev[1]*(-ct*sa) + T_prev[2]*ca
        T_new_03 = T_prev[0]*(a*ct) + T_prev[1]*(a*st) + T_prev[2]*d + T_prev[3]
        
        T_new_10 = T_prev[4]*ct + T_prev[5]*st + T_prev[6]*0.0
        T_new_11 = T_prev[4]*(-st*ca) + T_prev[5]*(ct*ca) + T_prev[6]*sa
        T_new_12 = T_prev[4]*(st*sa) + T_prev[5]*(-ct*sa) + T_prev[6]*ca
        T_new_13 = T_prev[4]*(a*ct) + T_prev[5]*(a*st) + T_prev[6]*d + T_prev[7]
        
        T_new_20 = T_prev[8]*ct + T_prev[9]*st + T_prev[10]*0.0
        T_new_21 = T_prev[8]*(-st*ca) + T_prev[9]*(ct*ca) + T_prev[10]*sa
        T_new_22 = T_prev[8]*(st*sa) + T_prev[9]*(-ct*sa) + T_prev[10]*ca
        T_new_23 = T_prev[8]*(a*ct) + T_prev[9]*(a*st) + T_prev[10]*d + T_prev[11]
        
        # Store T_0^i at index (i+1)*16
        T_curr = &T_all[(i + 1) * 16]
        T_curr[0] = T_new_00; T_curr[1] = T_new_01; T_curr[2] = T_new_02; T_curr[3] = T_new_03
        T_curr[4] = T_new_10; T_curr[5] = T_new_11; T_curr[6] = T_new_12; T_curr[7] = T_new_13
        T_curr[8] = T_new_20; T_curr[9] = T_new_21; T_curr[10]= T_new_22; T_curr[11]= T_new_23
        T_curr[12]= 0.0;      T_curr[13]= 0.0;      T_curr[14]= 0.0;      T_curr[15]= 1.0
        
    # End-effector position is in T_0^6, which is at index 6*16 = 96
    cdef double[3] p_end
    p_end[0] = T_all[96 + 3]
    p_end[1] = T_all[96 + 7]
    p_end[2] = T_all[96 + 11]
    
    cdef double[3] z
    cdef double[3] p_joint
    cdef double[3] r
    
    for i in range(6):
        if i == 0:
            # First joint: axis is z_0 = [0, 0, 1], position is origin
            z[0] = 0.0
            z[1] = 0.0
            z[2] = 1.0
            p_joint[0] = 0.0
            p_joint[1] = 0.0
            p_joint[2] = 0.0
        else:
            # T_0^{i-1} is at index i*16
            T_prev = &T_all[i * 16]
            
            # z_{i-1} is the third column of rotation matrix
            z[0] = T_prev[2]
            z[1] = T_prev[6]
            z[2] = T_prev[10]
            
            # p_{i-1} is the translation vector
            p_joint[0] = T_prev[3]
            p_joint[1] = T_prev[7]
            p_joint[2] = T_prev[11]
        
        # Compute r = p_end - p_joint
        r[0] = p_end[0] - p_joint[0]
        r[1] = p_end[1] - p_joint[1]
        r[2] = p_end[2] - p_joint[2]
        
        # Linear velocity: J_v = z x r
        # Cross product: [z_y * r_z - z_z * r_y, z_z * r_x - z_x * r_z, z_x * r_y - z_y * r_x]
        jacobian[0 * 6 + i] = z[1] * r[2] - z[2] * r[1]  # J_v[0]
        jacobian[1 * 6 + i] = z[2] * r[0] - z[0] * r[2]  # J_v[1]
        jacobian[2 * 6 + i] = z[0] * r[1] - z[1] * r[0]  # J_v[2]
        
        # Angular velocity: J_omega = z
        jacobian[3 * 6 + i] = z[0]  # J_omega[0]
        jacobian[4 * 6 + i] = z[1]  # J_omega[1]
        jacobian[5 * 6 + i] = z[2]  # J_omega[2]

# ==================================================================================================
