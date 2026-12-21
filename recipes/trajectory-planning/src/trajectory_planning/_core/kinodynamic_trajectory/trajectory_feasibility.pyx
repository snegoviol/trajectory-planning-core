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

from libc.math cimport fabs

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
    Compute the maximum constraint violation ratio of a trajectory.

    Velocities, accelerations and torques are compared with sign-aware limits:
    a non-negative value with the upper bound, a negative value with the lower
    bound. Positions are not checked: the path is monotonic between two
    configurations that already lie within the position limits.

    Parameters
    ----------
    num_nodes : Py_ssize_t
        Number of time nodes `N`.
    positions : double*
        Joint positions of shape `(N, 6)`, row-major. Not used.
    velocities : double*
        Joint velocities of shape `(N, 6)`, row-major.
    accelerations : double*
        Joint accelerations of shape `(N, 6)`, row-major.
    torques : double*
        Joint torques of shape `(N, 6)`, row-major.
    constraints : double*
        Limits of shape `(6, 8)`, row-major. Columns are position, velocity,
        acceleration and torque `min, max` pairs.

    Returns
    -------
    double
        Maximum ratio of a value to its limit, never less than `1.0`.
        The value `1.0` means that no violation was found.
    """
    cdef Py_ssize_t i, j
    cdef double max_violation = 1.0
    cdef double current_ratio
    cdef double eps = 1e-9

    cdef double vel_val, acc_val, tau_val, limit

    for i in range(num_nodes):
        for j in range(6):
            # Flat indexing for 2D arrays passed as 1D pointers (row * width + col)
            vel_val = velocities[i * 6 + j]
            acc_val = accelerations[i * 6 + j]
            tau_val = torques[i * 6 + j]

            # sign-aware limit: max for positive values, -min for negative ones
            limit = constraints[j * 8 + 3] if vel_val >= 0.0 else -constraints[j * 8 + 2]
            current_ratio = fabs(vel_val) / (limit + eps)
            if current_ratio > max_violation:
                max_violation = current_ratio

            # sign-aware limit: max for positive values, -min for negative ones
            limit = constraints[j * 8 + 5] if acc_val >= 0.0 else -constraints[j * 8 + 4]
            current_ratio = fabs(acc_val) / (limit + eps)
            if current_ratio > max_violation:
                max_violation = current_ratio

            # sign-aware limit: max for positive values, -min for negative ones
            limit = constraints[j * 8 + 7] if tau_val >= 0.0 else -constraints[j * 8 + 6]
            current_ratio = fabs(tau_val) / (limit + eps)
            if current_ratio > max_violation:
                max_violation = current_ratio

    return max_violation

# ==================================================================================================
