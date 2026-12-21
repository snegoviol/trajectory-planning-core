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
# recipes/trajectory-planning/src/trajectory_planning/_core/kinodynamic_trajectory/__init__.pyx
# ==================================================================================================

from cython.parallel cimport prange
from libc.math cimport sqrt, fabs, fmax
from .trajectory_interpolation cimport interpolate_trajectory
from .inverse_dynamics cimport compute_inverse_dynamics
from .trajectory_feasibility cimport compute_trajectory_feasibility

# ==================================================================================================

cdef int compute_kinodynamic_trajectory(
    const double* initial_joint_positions,
    const double* target_joint_positions,
    const double* constraints,
    const double* dh_parameters,
    const double* masses,
    const double* centers_of_mass,
    const double* inertia_tensors,
    const double* gravity,
    Py_ssize_t num_steps,
    double initial_duration,
    Py_ssize_t max_iterations,
    double safety_margin,
    double* out_time_grid,
    double* out_positions,
    double* out_velocities,
    double* out_accelerations,
    double* out_torques,
    double* out_final_duration,
) noexcept nogil:
    """
    Iteratively scale trajectory duration to satisfy kinodynamic constraints.

    The duration is first raised to the exact lower bound imposed by the velocity
    and acceleration limits, using the closed-form peaks of the quintic
    polynomial: `15 / 8` for the first derivative and `10 / sqrt(3)` for the
    second one. Then the path is interpolated, inverse dynamics is evaluated at
    every node and, while any limit is violated, the duration is rescaled as
    `T_new = T_old * sqrt(violation) * safety_margin`, where `violation` is the
    maximum ratio of a value to its limit.

    Parameters
    ----------
    initial_joint_positions : pointer to array of shape `(6,)`
        Initial joint configuration.
    target_joint_positions : pointer to array of shape `(6,)`
        Target joint configuration.
    constraints : pointer to array of shape `(6, 8)`
        Physical limits for all joints, stored in flat row-major order.
    dh_parameters : pointer to array of shape `(6, 3)`
        Denavit-Hartenberg parameters, stored in flat row-major order.
    masses : pointer to array of shape `(6,)`
        Link masses.
    centers_of_mass : pointer to array of shape `(6, 3)`
        Link centers of mass, stored in flat row-major order.
    inertia_tensors : pointer to array of shape `(6, 3, 3)`
        Link inertia tensors, stored in flat row-major order.
    gravity : pointer to array of shape `(3,)`
        Gravity vector.
    num_steps : Py_ssize_t
        Number of discrete time steps in the trajectory.
    initial_duration : double
        Lower bound of the total trajectory duration in seconds.
    max_iterations : Py_ssize_t
        Maximum number of scaling iterations allowed.
    safety_margin : double
        Multiplicative safety factor applied to the scaled duration.
    out_time_grid : pointer to array of shape `(num_steps + 1,)`
        Pre-allocated output array for the time grid.
    out_positions : pointer to array of shape `(num_steps + 1, 6)`
        Pre-allocated output array, stored in flat row-major order.
    out_velocities : pointer to array of shape `(num_steps + 1, 6)`
        Pre-allocated output array, stored in flat row-major order.
    out_accelerations : pointer to array of shape `(num_steps + 1, 6)`
        Pre-allocated output array, stored in flat row-major order.
    out_torques : pointer to array of shape `(num_steps + 1, 6)`
        Pre-allocated output array, stored in flat row-major order.
    out_final_duration : pointer to double
        Pointer to store the final computed trajectory duration.

    Returns
    -------
    int
        Status code:

        - `0` : all constraints are satisfied.
        - `1` : not satisfied within `max_iterations`.
        - `2` : infeasible along this path at any duration, because a static
          endpoint torque exceeds its limit or motion is required in a direction
          with a zero velocity or acceleration limit.

    Notes
    -----
    Torques are checked at the time nodes only. Output arrays are fully
    meaningful only if the status is `0`.
    """
    cdef double current_duration = initial_duration
    cdef double max_violation = 0.0
    cdef Py_ssize_t attempt
    cdef Py_ssize_t num_nodes = num_steps + 1
    cdef Py_ssize_t k
    cdef double dt, delta, vel_limit, acc_limit, limit, tau
    cdef Py_ssize_t j, side

    # Velocity and acceleration peaks of the quintic are known in closed form:
    # max|s'| = 15/8, max|s''| = 10/sqrt(3). This gives the exact minimal duration.
    for j in range(6):
        delta = target_joint_positions[j] - initial_joint_positions[j]
        if delta == 0.0:
            continue
        vel_limit = constraints[j*8+3] if delta > 0.0 else -constraints[j*8+2]
        # acceleration changes sign during the motion, so both bounds apply
        acc_limit = constraints[j*8+5]
        if -constraints[j*8+4] < acc_limit:
            acc_limit = -constraints[j*8+4]
        if vel_limit <= 0.0 or acc_limit <= 0.0:
            out_final_duration[0] = current_duration
            return 2
        current_duration = fmax(current_duration, 1.875 * fabs(delta) / vel_limit)
        current_duration = fmax(current_duration, sqrt(5.773502691896258 * fabs(delta) / acc_limit))

    for attempt in range(max_iterations):
        # 1. Kinematic interpolation: Generate smooth joint profiles
        interpolate_trajectory(
            initial_joint_positions,
            target_joint_positions,
            constraints,
            current_duration,
            num_steps,
            out_positions,
            out_velocities,
            out_accelerations
        )

        # 2. Inverse dynamics: Compute required torques in parallel
        # Pointer arithmetic advances by 6 (num_joints) for each time node k

        # NOTE: ThreadSanitizer may report false positive data races
        # on OpenMP loop variables. This can happen because TSan may
        # not correctly recognize OpenMP synchronization performed
        # by libgomp.
        #
        # GCC Bugzilla #55561 documents this limitation:
        # https://gcc.gnu.org/bugzilla/show_bug.cgi?id=55561
        #
        # Google Sanitizers Wiki explains why synchronization in
        # non-instrumented code can cause false positive reports:
        # https://github.com/google/sanitizers/wiki/ThreadSanitizerCppManual
        #
        # Cython guarantees that `k` is private in this parallel loop.
        #
        # To check whether the warning is related to parallel execution:
        #   OMP_NUM_THREADS=1 pixi run test-tsan
        for k in prange(num_nodes, schedule="static"):
            compute_inverse_dynamics(
                out_positions + k * 6,
                out_velocities + k * 6,
                out_accelerations + k * 6,
                dh_parameters,
                masses,
                centers_of_mass,
                inertia_tensors,
                gravity,
                out_torques + k * 6
            )

        # 3. Feasibility check: Find the maximum violation ratio across all nodes
        max_violation = compute_trajectory_feasibility(
            num_nodes,
            out_positions,
            out_velocities,
            out_accelerations,
            out_torques,
            constraints
        )

        # Endpoint torques are purely gravitational and do not depend on duration
        for side in range(2):
            for j in range(6):
                tau = out_torques[side * num_steps * 6 + j]
                limit = constraints[j*8+7] if tau >= 0.0 else -constraints[j*8+6]
                if fabs(tau) > limit + 1e-9:
                    out_final_duration[0] = current_duration
                    return 2

        # 4. Convergence check
        if max_violation <= 1.0:
            out_final_duration[0] = current_duration
            
            # Populate the output time grid
            dt = current_duration / <double>num_steps
            for k in range(num_nodes):
                out_time_grid[k] = <double>k * dt
                
            return 0

        # 5. Time scaling: Increase duration to reduce accelerations/torques
        # T_new = T_old * sqrt(violation) * safety_margin
        # (only torques can still be violated here)
        current_duration = current_duration * sqrt(max_violation) * safety_margin

    # Failed to converge within max_iterations
    out_final_duration[0] = current_duration
    return 1

# ==================================================================================================
