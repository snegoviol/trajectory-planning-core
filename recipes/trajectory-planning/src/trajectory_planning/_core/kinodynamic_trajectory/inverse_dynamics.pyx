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
# recipes/trajectory-planning/src/trajectory_planning/_core/kinodynamic_trajectory/inverse_dynamics.pyx
# ==================================================================================================

from libc.math cimport sin, cos

# ==================================================================================================

cdef inline void compute_forward_step(
    double theta, double a, double d, double alpha,
    double q_dot, double q_ddot,
    const double* omega_prev, const double* omega_dot_prev, const double* v_dot_prev,
    const double* p_com,
    double* omega_out, double* omega_dot_out, double* v_dot_out, double* v_dot_com_out
) noexcept nogil:
    """
    Compute forward pass dynamics for a single link.
    Propagates angular velocity, angular acceleration, and linear acceleration 
    from the previous link to the current link's center of mass.
    """
    cdef double c_theta = cos(theta)
    cdef double s_theta = sin(theta)
    cdef double c_alpha = cos(alpha)
    cdef double s_alpha = sin(alpha)
    
    # Rotation matrix R from frame i-1 to frame i
    cdef double R00 = c_theta, R01 = -s_theta * c_alpha, R02 = s_theta * s_alpha
    cdef double R10 = s_theta, R11 = c_theta * c_alpha,  R12 = -c_theta * s_alpha
    cdef double R20 = 0.0,    R21 = s_alpha,             R22 = c_alpha
    
    # Angular velocity: omega = R * omega_prev + [0, 0, q_dot]
    omega_out[0] = R00 * omega_prev[0] + R01 * omega_prev[1] + R02 * omega_prev[2]
    omega_out[1] = R10 * omega_prev[0] + R11 * omega_prev[1] + R12 * omega_prev[2]
    omega_out[2] = R20 * omega_prev[0] + R21 * omega_prev[1] + R22 * omega_prev[2] + q_dot
    
    # Angular acceleration: omega_dot = R * omega_dot_prev + R * omega_prev x [0, 0, q_dot] + [0, 0, q_ddot]
    cdef double R_omega_prev_0 = R00 * omega_prev[0] + R01 * omega_prev[1] + R02 * omega_prev[2]
    cdef double R_omega_prev_1 = R10 * omega_prev[0] + R11 * omega_prev[1] + R12 * omega_prev[2]
    cdef double R_omega_prev_2 = R20 * omega_prev[0] + R21 * omega_prev[1] + R22 * omega_prev[2]
    
    omega_dot_out[0] = R00 * omega_dot_prev[0] + R01 * omega_dot_prev[1] + R02 * omega_dot_prev[2] + R_omega_prev_1 * q_dot
    omega_dot_out[1] = R10 * omega_dot_prev[0] + R11 * omega_dot_prev[1] + R12 * omega_dot_prev[2] - R_omega_prev_0 * q_dot
    omega_dot_out[2] = R20 * omega_dot_prev[0] + R21 * omega_dot_prev[1] + R22 * omega_dot_prev[2] + q_ddot
    
    # Joint vector p from frame i-1 to frame i
    cdef double p_joint_0 = a
    cdef double p_joint_1 = -d * s_alpha
    cdef double p_joint_2 = d * c_alpha
    
    # Linear acceleration: v_dot = R * v_dot_prev + omega_dot x p + omega x (omega x p)
    v_dot_out[0] = R00 * v_dot_prev[0] + R01 * v_dot_prev[1] + R02 * v_dot_prev[2]
    v_dot_out[1] = R10 * v_dot_prev[0] + R11 * v_dot_prev[1] + R12 * v_dot_prev[2]
    v_dot_out[2] = R20 * v_dot_prev[0] + R21 * v_dot_prev[1] + R22 * v_dot_prev[2]
    
    # omega_dot x p
    v_dot_out[0] += omega_dot_out[1] * p_joint_2 - omega_dot_out[2] * p_joint_1
    v_dot_out[1] += omega_dot_out[2] * p_joint_0 - omega_dot_out[0] * p_joint_2
    v_dot_out[2] += omega_dot_out[0] * p_joint_1 - omega_dot_out[1] * p_joint_0
    
    # omega x (omega x p)
    cdef double omega_cross_p_0 = omega_out[1] * p_joint_2 - omega_out[2] * p_joint_1
    cdef double omega_cross_p_1 = omega_out[2] * p_joint_0 - omega_out[0] * p_joint_2
    cdef double omega_cross_p_2 = omega_out[0] * p_joint_1 - omega_out[1] * p_joint_0
    
    v_dot_out[0] += omega_out[1] * omega_cross_p_2 - omega_out[2] * omega_cross_p_1
    v_dot_out[1] += omega_out[2] * omega_cross_p_0 - omega_out[0] * omega_cross_p_2
    v_dot_out[2] += omega_out[0] * omega_cross_p_1 - omega_out[1] * omega_cross_p_0
    
    # Acceleration at center of mass: v_dot_com = v_dot + omega_dot x p_com + omega x (omega x p_com)
    v_dot_com_out[0] = v_dot_out[0]
    v_dot_com_out[1] = v_dot_out[1]
    v_dot_com_out[2] = v_dot_out[2]
    
    # omega_dot x p_com
    v_dot_com_out[0] += omega_dot_out[1] * p_com[2] - omega_dot_out[2] * p_com[1]
    v_dot_com_out[1] += omega_dot_out[2] * p_com[0] - omega_dot_out[0] * p_com[2]
    v_dot_com_out[2] += omega_dot_out[0] * p_com[1] - omega_dot_out[1] * p_com[0]
    
    # omega x (omega x p_com)
    cdef double omega_cross_pcom_0 = omega_out[1] * p_com[2] - omega_out[2] * p_com[1]
    cdef double omega_cross_pcom_1 = omega_out[2] * p_com[0] - omega_out[0] * p_com[2]
    cdef double omega_cross_pcom_2 = omega_out[0] * p_com[1] - omega_out[1] * p_com[0]
    
    v_dot_com_out[0] += omega_out[1] * omega_cross_pcom_2 - omega_out[2] * omega_cross_pcom_1
    v_dot_com_out[1] += omega_out[2] * omega_cross_pcom_0 - omega_out[0] * omega_cross_pcom_2
    v_dot_com_out[2] += omega_out[0] * omega_cross_pcom_1 - omega_out[1] * omega_cross_pcom_0

# ==================================================================================================

cdef inline void compute_backward_step(
    double theta, double alpha,
    double mass,
    const double* p_com,
    const double* inertia_row0, const double* inertia_row1, const double* inertia_row2,
    const double* omega, const double* omega_dot, const double* v_dot_com,
    const double* f_next, const double* n_next,
    double* f_out, double* n_out, double* torque_out
) noexcept nogil:
    """
    Compute backward pass dynamics for a single link.
    Propagates forces and moments from the next link to the current link,
    and extracts the required joint torque.
    """
    cdef double c_theta = cos(theta)
    cdef double s_theta = sin(theta)
    cdef double c_alpha = cos(alpha)
    cdef double s_alpha = sin(alpha)
    
    # Rotation matrix transpose R^T (from frame i to frame i-1)
    cdef double RT00 = c_theta, RT01 = s_theta, RT02 = 0.0
    cdef double RT10 = -s_theta * c_alpha, RT11 = c_theta * c_alpha, RT12 = s_alpha
    cdef double RT20 = s_theta * s_alpha, RT21 = -c_theta * s_alpha, RT22 = c_alpha
    
    # Force: f = R^T * f_next + mass * v_dot_com
    f_out[0] = RT00 * f_next[0] + RT01 * f_next[1] + RT02 * f_next[2] + mass * v_dot_com[0]
    f_out[1] = RT10 * f_next[0] + RT11 * f_next[1] + RT12 * f_next[2] + mass * v_dot_com[1]
    f_out[2] = RT20 * f_next[0] + RT21 * f_next[1] + RT22 * f_next[2] + mass * v_dot_com[2]
    
    # Moment: n = R^T * n_next + p_com x (mass * v_dot_com) + I * omega_dot + omega x (I * omega)
    n_out[0] = RT00 * n_next[0] + RT01 * n_next[1] + RT02 * n_next[2]
    n_out[1] = RT10 * n_next[0] + RT11 * n_next[1] + RT12 * n_next[2]
    n_out[2] = RT20 * n_next[0] + RT21 * n_next[1] + RT22 * n_next[2]
    
    # p_com x (mass * v_dot_com)
    n_out[0] += p_com[1] * (mass * v_dot_com[2]) - p_com[2] * (mass * v_dot_com[1])
    n_out[1] += p_com[2] * (mass * v_dot_com[0]) - p_com[0] * (mass * v_dot_com[2])
    n_out[2] += p_com[0] * (mass * v_dot_com[1]) - p_com[1] * (mass * v_dot_com[0])
    
    # I * omega_dot
    n_out[0] += inertia_row0[0] * omega_dot[0] + inertia_row0[1] * omega_dot[1] + inertia_row0[2] * omega_dot[2]
    n_out[1] += inertia_row1[0] * omega_dot[0] + inertia_row1[1] * omega_dot[1] + inertia_row1[2] * omega_dot[2]
    n_out[2] += inertia_row2[0] * omega_dot[0] + inertia_row2[1] * omega_dot[1] + inertia_row2[2] * omega_dot[2]
    
    # I * omega
    cdef double I_omega_0 = inertia_row0[0] * omega[0] + inertia_row0[1] * omega[1] + inertia_row0[2] * omega[2]
    cdef double I_omega_1 = inertia_row1[0] * omega[0] + inertia_row1[1] * omega[1] + inertia_row1[2] * omega[2]
    cdef double I_omega_2 = inertia_row2[0] * omega[0] + inertia_row2[1] * omega[1] + inertia_row2[2] * omega[2]
    
    # omega x (I * omega)
    n_out[0] += omega[1] * I_omega_2 - omega[2] * I_omega_1
    n_out[1] += omega[2] * I_omega_0 - omega[0] * I_omega_2
    n_out[2] += omega[0] * I_omega_1 - omega[1] * I_omega_0
    
    # Extract joint torque: torque = n[2] (projection onto z-axis of joint frame)
    torque_out[0] = n_out[2]

# ==================================================================================================

cdef void compute_inverse_dynamics(
    const double* joint_positions,
    const double* joint_velocities,
    const double* joint_accelerations,
    const double* dh_parameters,
    const double* masses,
    const double* centers_of_mass,
    const double* inertia_tensors,
    const double* gravity,
    double* joint_torques,
) noexcept nogil:
    """
    Compute joint torques using the Recursive Newton-Euler Algorithm (RNEA).

    Implements the efficient O(n) algorithm for inverse dynamics of serial 
    manipulators. The algorithm consists of two passes:
    1. Forward pass: Propagate angular velocities, angular accelerations, and 
       linear accelerations from base to end-effector.
    2. Backward pass: Propagate forces and moments from end-effector to base,
       extracting joint torques.

    The dynamics equation solved is:
    tau = M(q) * q_ddot + C(q, q_dot) * q_dot + g(q)

    Parameters
    ----------
    joint_positions : pointer to array of shape (6,)
        Joint configuration.
    joint_velocities : pointer to array of shape (6,)
        Joint velocities.
    joint_accelerations : pointer to array of shape (6,)
        Joint accelerations.
    dh_parameters : pointer to array of shape (18,)
        Denavit-Hartenberg parameters of shape (6, 3) formatted as 
        [a_i, d_i, alpha_i] for each joint, stored in flat order.
    masses : pointer to array of shape (6,)
        Link masses.
    centers_of_mass : pointer to array of shape (18,)
        Link centers of mass of shape (6, 3) in link coordinate frames, 
        stored in flat order.
    inertia_tensors : pointer to array of shape (54,)
        Link inertia tensors of shape (6, 3, 3) in link coordinate frames, 
        stored in flat order.
    gravity : pointer to array of shape (3,)
        Gravity vector in base frame.
    joint_torques : pointer to array of shape (6,)
        Pre-allocated output array for computed torques.
    """
    cdef Py_ssize_t i
    
    # Forward pass variables (current link state)
    cdef double[3] omega = [0.0, 0.0, 0.0]
    cdef double[3] omega_dot = [0.0, 0.0, 0.0]
    cdef double[3] v_dot = [-gravity[0], -gravity[1], -gravity[2]]
    
    # Forward pass variables (stored for all 6 links for backward pass)
    cdef double[18] omega_all
    cdef double[18] omega_dot_all
    cdef double[18] v_dot_com_all
    
    # Backward pass variables (current link state)
    cdef double[3] f = [0.0, 0.0, 0.0]
    cdef double[3] n = [0.0, 0.0, 0.0]
    
    # Temporary arrays for forward step
    cdef double[3] omega_new, omega_dot_new, v_dot_new, v_dot_com_new

    # ----------------------------------------------------------------------------------------------
    # Forward pass: Base to end-effector
    # ----------------------------------------------------------------------------------------------
    for i in range(6):
        compute_forward_step(
            joint_positions[i],
            dh_parameters[i * 3 + 0],
            dh_parameters[i * 3 + 1],
            dh_parameters[i * 3 + 2],
            joint_velocities[i],
            joint_accelerations[i],
            omega, omega_dot, v_dot,
            &centers_of_mass[i * 3],
            omega_new, omega_dot_new, v_dot_new, v_dot_com_new
        )
        
        # Update current state for next iteration
        omega[0] = omega_new[0]; omega[1] = omega_new[1]; omega[2] = omega_new[2]
        omega_dot[0] = omega_dot_new[0]; omega_dot[1] = omega_dot_new[1]; omega_dot[2] = omega_dot_new[2]
        v_dot[0] = v_dot_new[0]; v_dot[1] = v_dot_new[1]; v_dot[2] = v_dot_new[2]
        
        # Store for backward pass
        omega_all[i * 3 + 0] = omega_new[0]
        omega_all[i * 3 + 1] = omega_new[1]
        omega_all[i * 3 + 2] = omega_new[2]
        
        omega_dot_all[i * 3 + 0] = omega_dot_new[0]
        omega_dot_all[i * 3 + 1] = omega_dot_new[1]
        omega_dot_all[i * 3 + 2] = omega_dot_new[2]
        
        v_dot_com_all[i * 3 + 0] = v_dot_com_new[0]
        v_dot_com_all[i * 3 + 1] = v_dot_com_new[1]
        v_dot_com_all[i * 3 + 2] = v_dot_com_new[2]
    
    # ----------------------------------------------------------------------------------------------
    # Backward pass: End-effector to base
    # ----------------------------------------------------------------------------------------------
    cdef double[3] f_new, n_new
    cdef double torque_val

    for i in range(5, -1, -1):
        compute_backward_step(
            joint_positions[i],
            dh_parameters[i * 3 + 2], # alpha
            masses[i],
            &centers_of_mass[i * 3],
            &inertia_tensors[i * 9 + 0],
            &inertia_tensors[i * 9 + 3],
            &inertia_tensors[i * 9 + 6],
            &omega_all[i * 3],
            &omega_dot_all[i * 3],
            &v_dot_com_all[i * 3],
            f, n,
            f_new, n_new, &torque_val
        )
        
        # Extract joint torque
        joint_torques[i] = torque_val
        
        # Update current state for next iteration (which is link i-1)
        f[0] = f_new[0]; f[1] = f_new[1]; f[2] = f_new[2]
        n[0] = n_new[0]; n[1] = n_new[1]; n[2] = n_new[2]

# ==================================================================================================
