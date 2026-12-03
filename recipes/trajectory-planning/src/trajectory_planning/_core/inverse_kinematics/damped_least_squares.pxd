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
# recipes/trajectory-planning/src/trajectory_planning/_core/inverse_kinematics/damped_least_squares.pxd
# ==================================================================================================

cdef void compute_damped_least_squares(
    const double* jacobian_flat,
    const double* error,
    double damping,
    double* delta_q,
) noexcept nogil

# ==================================================================================================
