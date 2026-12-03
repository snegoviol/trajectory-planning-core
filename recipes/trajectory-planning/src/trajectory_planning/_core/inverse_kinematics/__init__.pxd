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
# recipes/trajectory-planning/src/trajectory_planning/_core/inverse_kinematics/__init__.pxd
# ==================================================================================================

cdef int compute_inverse_kinematics(
    const double* initial_joint_positions,
    const double* target_pose,
    const double* dh_parameters,
    const double* constraints,
    double tolerance,
    double damping,
    int max_iterations,
    double* joint_positions,
) noexcept nogil

# ==================================================================================================
