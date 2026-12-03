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
# recipes/trajectory-planning/src/trajectory_planning/_core/kinodynamic_trajectory/__init__.pxd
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
) noexcept nogil

# ==================================================================================================
