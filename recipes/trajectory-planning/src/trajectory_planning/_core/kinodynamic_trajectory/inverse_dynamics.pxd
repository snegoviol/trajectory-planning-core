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
# recipes/trajectory-planning/src/trajectory_planning/_core/kinodynamic_trajectory/inverse_dynamics.pxd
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
) noexcept nogil

# ==================================================================================================
