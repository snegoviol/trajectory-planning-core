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
from libc.math cimport sqrt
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

    This function performs kinodynamic trajectory scaling. It interpolates a 
    geometric path, computes inverse dynamics, and checks for constraint violations.
    If violations are detected, the trajectory duration is scaled by 
    T_new = T_old * sqrt(v_max) * safety_margin, where v_max is the maximum 
    constraint violation ratio.

    Parameters
    ----------
    initial_joint_positions : pointer to array of shape (6,)
        Initial joint configuration.
    target_joint_positions : pointer to array of shape (6,)
        Target joint configuration.
    constraints : pointer to array of shape (6, 8)
        Physical limits for all joints, stored in flat row-major order.
    dh_parameters : pointer to array of shape (6, 3)
        Denavit-Hartenberg parameters, stored in flat row-major order.
    masses : pointer to array of shape (6,)
        Link masses.
    centers_of_mass : pointer to array of shape (6, 3)
        Link centers of mass, stored in flat row-major order.
    inertia_tensors : pointer to array of shape (6, 3, 3)
        Link inertia tensors, stored in flat row-major order.
    gravity : pointer to array of shape (3,)
        Gravity vector.
    num_steps : Py_ssize_t
        Number of discrete time steps in the trajectory.
    initial_duration : double
        Initial guess for the total trajectory duration in seconds.
    max_iterations : Py_ssize_t
        Maximum number of scaling iterations allowed.
    safety_margin : double
        Multiplicative safety factor applied to the scaled duration.
    out_time_grid : pointer to array of shape (num_steps + 1,)
        Pre-allocated output array for the time grid.
    out_positions : pointer to array of shape (num_steps + 1, 6)
        Pre-allocated output array, stored in flat row-major order.
    out_velocities : pointer to array of shape (num_steps + 1, 6)
        Pre-allocated output array, stored in flat row-major order.
    out_accelerations : pointer to array of shape (num_steps + 1, 6)
        Pre-allocated output array, stored in flat row-major order.
    out_torques : pointer to array of shape (num_steps + 1, 6)
        Pre-allocated output array, stored in flat row-major order.
    out_final_duration : pointer to double
        Pointer to store the final computed trajectory duration.

    Returns
    -------
    int
        Status code. Returns 0 if constraints are satisfied within 
        max_iterations, or 1 if the trajectory remains infeasible 
        after all iterations.
    """
    cdef double current_duration = initial_duration
    cdef double max_violation = 0.0
    cdef Py_ssize_t attempt
    cdef Py_ssize_t num_nodes = num_steps + 1
    cdef Py_ssize_t k
    cdef double dt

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
        current_duration = current_duration * sqrt(max_violation) * safety_margin

    # Failed to converge within max_iterations
    out_final_duration[0] = current_duration
    return 1

# ==================================================================================================
