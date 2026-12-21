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
# recipes/trajectory-planning/src/trajectory_planning/_core/kinodynamic_trajectory/trajectory_interpolation.pyx
# ==================================================================================================

cdef void interpolate_trajectory(
    const double* initial_joint_positions,
    const double* target_joint_positions,
    const double* constraints,
    double trajectory_duration,
    Py_ssize_t num_trajectory_steps,
    double* trajectory_positions,
    double* trajectory_velocities,
    double* trajectory_accelerations,
) noexcept nogil:
    """
    Interpolate a smooth trajectory between initial and target joint positions.

    Uses a quintic polynomial interpolation to guarantee continuity in position,
    velocity, and acceleration, assuming zero boundary conditions for velocity
    and acceleration at the start and end of the trajectory.

    Parameters
    ----------
    initial_joint_positions : pointer to array of shape `(6,)`
        Initial joint configuration.
    target_joint_positions : pointer to array of shape `(6,)`
        Target joint configuration.
    constraints : pointer to array of shape `(6, 8)`
        Physical limits (reserved for future constraint-aware scaling).
    trajectory_duration : double
        Total duration of the trajectory in seconds. Must be strictly positive.
    num_trajectory_steps : Py_ssize_t
        Number of discrete time steps in the trajectory.
    trajectory_positions : pointer to array of shape `(num_trajectory_steps + 1, 6)`
        Pre-allocated output array, stored in flat row-major order.
    trajectory_velocities : pointer to array of shape `(num_trajectory_steps + 1, 6)`
        Pre-allocated output array, stored in flat row-major order.
    trajectory_accelerations : pointer to array of shape `(num_trajectory_steps + 1, 6)`
        Pre-allocated output array, stored in flat row-major order.
    """
    cdef Py_ssize_t k, j
    cdef double tau, tau2, tau3, tau4, tau5
    cdef double s, ds_dtau, d2s_dtau2
    cdef double dt, dt2
    cdef double delta_q

    dt = trajectory_duration
    dt2 = dt * dt

    for k in range(num_trajectory_steps + 1):
        tau = <double>k / <double>num_trajectory_steps
        tau2 = tau * tau
        tau3 = tau2 * tau
        tau4 = tau3 * tau
        tau5 = tau4 * tau

        # Quintic polynomial and its derivatives w.r.t normalized time tau
        s = 10.0 * tau3 - 15.0 * tau4 + 6.0 * tau5
        ds_dtau = 30.0 * tau2 - 60.0 * tau3 + 30.0 * tau4
        d2s_dtau2 = 60.0 * tau - 180.0 * tau2 + 120.0 * tau3

        # Chain rule for physical time derivatives
        # s_dot = ds_dtau / dt
        # s_ddot = d2s_dtau2 / (dt^2)

        for j in range(6):
            delta_q = target_joint_positions[j] - initial_joint_positions[j]
            
            # Flat indexing for 2D arrays: row * width + col
            trajectory_positions[k * 6 + j] = initial_joint_positions[j] + delta_q * s
            trajectory_velocities[k * 6 + j] = delta_q * (ds_dtau / dt)
            trajectory_accelerations[k * 6 + j] = delta_q * (d2s_dtau2 / dt2)

# ==================================================================================================
