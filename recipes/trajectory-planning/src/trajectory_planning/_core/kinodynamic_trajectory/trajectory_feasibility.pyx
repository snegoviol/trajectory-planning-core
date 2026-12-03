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
# recipes/trajectory-planning/src/trajectory_planning/_core/kinodynamic_trajectory/trajectory_feasibility.pyx
# ==================================================================================================

from libc.math cimport fabs, fmax

# ==================================================================================================

cdef double compute_trajectory_feasibility(
    Py_ssize_t num_nodes,
    const double* positions,
    const double* velocities,
    const double* accelerations,
    const double* torques,
    const double* constraints,
) noexcept nogil:
    """
    Compute the maximum constraint violation ratio for a given trajectory.

    Evaluates positions, velocities, accelerations, and torques against the 
    provided physical constraints. Returns the maximum ratio of the actual 
    value to the allowed limit. A return value <= 1.0 indicates the 
    trajectory is fully feasible. A value > 1.0 indicates the factor by 
    which the trajectory duration must be scaled to satisfy dynamics.

    Parameters
    ----------
    num_nodes : Py_ssize_t
        Number of discrete time steps in the trajectory (N).
    positions : pointer to array of shape (N, 6)
        Joint positions, stored in flat row-major order.
    velocities : pointer to array of shape (N, 6)
        Joint velocities, stored in flat row-major order.
    accelerations : pointer to array of shape (N, 6)
        Joint accelerations, stored in flat row-major order.
    torques : pointer to array of shape (N, 6)
        Joint torques, stored in flat row-major order.
    constraints : pointer to array of shape (6, 8)
        Physical limits formatted as 
        [pos_min, pos_max, vel_min, vel_max, acc_min, acc_max, tau_min, tau_max] 
        for each joint, stored in flat row-major order.

    Returns
    -------
    double
        The maximum violation ratio across all joints and time steps. 
        Returns 1.0 if no violations are found.
    """
    cdef Py_ssize_t i, j
    cdef double max_violation = 1.0
    cdef double current_ratio
    cdef double eps = 1e-9

    cdef double pos_val, vel_val, acc_val, tau_val
    cdef double pos_min, pos_max, vel_limit, acc_limit, tau_limit

    for i in range(num_nodes):
        for j in range(6):
            # Flat indexing for 2D arrays passed as 1D pointers (row * width + col)
            pos_val = positions[i * 6 + j]
            vel_val = velocities[i * 6 + j]
            acc_val = accelerations[i * 6 + j]
            tau_val = torques[i * 6 + j]

            pos_min = constraints[j * 8 + 0]
            pos_max = constraints[j * 8 + 1]
            
            # Position check (only evaluated if out of bounds)
            if pos_val > pos_max:
                current_ratio = (pos_val - pos_max) / (fabs(pos_max) + eps) + 1.0
                if current_ratio > max_violation:
                    max_violation = current_ratio
            elif pos_val < pos_min:
                current_ratio = (pos_min - pos_val) / (fabs(pos_min) + eps) + 1.0
                if current_ratio > max_violation:
                    max_violation = current_ratio

            # Velocity check (magnitude-based)
            vel_limit = fmax(fabs(constraints[j * 8 + 2]), fabs(constraints[j * 8 + 3]))
            current_ratio = fabs(vel_val) / (vel_limit + eps)
            if current_ratio > max_violation:
                max_violation = current_ratio

            # Acceleration check (magnitude-based)
            acc_limit = fmax(fabs(constraints[j * 8 + 4]), fabs(constraints[j * 8 + 5]))
            current_ratio = fabs(acc_val) / (acc_limit + eps)
            if current_ratio > max_violation:
                max_violation = current_ratio

            # Torque check (magnitude-based)
            tau_limit = fmax(fabs(constraints[j * 8 + 6]), fabs(constraints[j * 8 + 7]))
            current_ratio = fabs(tau_val) / (tau_limit + eps)
            if current_ratio > max_violation:
                max_violation = current_ratio

    return max_violation

# ==================================================================================================
