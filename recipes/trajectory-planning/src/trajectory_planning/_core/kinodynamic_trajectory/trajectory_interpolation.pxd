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
# recipes/trajectory-planning/src/trajectory_planning/_core/kinodynamic_trajectory/trajectory_interpolation.pxd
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
) noexcept nogil

# ==================================================================================================
