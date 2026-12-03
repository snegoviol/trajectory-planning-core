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
# recipes/trajectory-planning/src/trajectory_planning/_core/inverse_kinematics/utils.pxd
# ==================================================================================================

cdef inline void precompute_dh_workspace(
    const double* joint_positions,
    const double* dh_parameters,
    double* dh_workspace,
) noexcept nogil

# ==================================================================================================

cdef inline void compute_se3_error(
    const double* current_pose_flat,
    const double* target_pose,
    double* pose_error,
) noexcept nogil

# ==================================================================================================
