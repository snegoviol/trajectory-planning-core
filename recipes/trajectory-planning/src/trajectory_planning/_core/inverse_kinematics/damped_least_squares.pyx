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
# recipes/trajectory-planning/src/trajectory_planning/_core/inverse_kinematics/damped_least_squares.pyx
# ==================================================================================================

from libc.math cimport sqrt

# ==================================================================================================

cdef inline void compute_jjt_plus_lambdaI(
    const double* J,
    double lambda_sq,
    double[6][6]* A_out
) noexcept nogil:
    """
    Compute the symmetric matrix `A = J J^T + lambda^2 I`.

    Parameters
    ----------
    J : double*
        Matrix of shape `(6, 6)`, row-major.
    lambda_sq : double
        Squared damping factor.
    A_out : double[6][6]*
        Output matrix.
    """
    cdef Py_ssize_t i, j, k
    cdef double sum_val

    for i in range(6):
        for j in range(i, 6):
            sum_val = 0.0
            for k in range(6):
                sum_val += J[i * 6 + k] * J[j * 6 + k]
            
            A_out[0][i][j] = sum_val
            A_out[0][j][i] = sum_val  # Symmetry
            
            if i == j:
                A_out[0][i][i] += lambda_sq

# ==================================================================================================

cdef inline void cholesky_decomposition(
    const double[6][6] A,
    double[6][6]* L_out
) noexcept nogil:
    """
    Compute the Cholesky factor `L` such that `A = L L^T`.

    A non-positive or tiny pivot (at most `1e-12`) is replaced to avoid NaN.

    Parameters
    ----------
    A : double[6][6]
        Symmetric positive-definite matrix.
    L_out : double[6][6]*
        Output; only the lower triangle is written.
    """
    cdef Py_ssize_t i, j, k
    cdef double sum_val, val

    for i in range(6):
        for j in range(i + 1):
            sum_val = 0.0
            for k in range(j):
                sum_val += L_out[0][i][k] * L_out[0][j][k]
            
            if i == j:
                val = A[i][i] - sum_val
                L_out[0][i][j] = sqrt(val) if val > 1e-12 else 1e-6
            else:
                L_out[0][i][j] = (A[i][j] - sum_val) / L_out[0][j][j]

# ==================================================================================================

cdef inline void forward_substitution(
    const double[6][6] L,
    const double* error,
    double* y_out
) noexcept nogil:
    """
    Solve the lower-triangular system `L y = error`.

    Parameters
    ----------
    L : double[6][6]
        Lower-triangular matrix.
    error : double*
        Right-hand side of shape `(6,)`.
    y_out : double*
        Output of shape `(6,)`.
    """
    cdef Py_ssize_t i, j
    cdef double sum_val

    for i in range(6):
        sum_val = 0.0
        for j in range(i):
            sum_val += L[i][j] * y_out[j]
        y_out[i] = (error[i] - sum_val) / L[i][i]

# ==================================================================================================

cdef inline void backward_substitution(
    const double[6][6] L,
    const double* y,
    double* x_out
) noexcept nogil:
    """
    Solve the upper-triangular system `L^T x = y`.

    Parameters
    ----------
    L : double[6][6]
        Lower-triangular matrix.
    y : double*
        Right-hand side of shape `(6,)`.
    x_out : double*
        Output of shape `(6,)`.
    """
    cdef Py_ssize_t i, j
    cdef double sum_val

    for i in range(5, -1, -1):
        sum_val = 0.0
        for j in range(i + 1, 6):
            sum_val += L[j][i] * x_out[j]
        x_out[i] = (y[i] - sum_val) / L[i][i]

# ==================================================================================================

cdef inline void compute_delta_q(
    const double* J,
    const double* x,
    double* delta_q_out
) noexcept nogil:
    """
    Compute the product `delta_q = J^T x`.

    Parameters
    ----------
    J : double*
        Matrix of shape `(6, 6)`, row-major.
    x : double*
        Vector of shape `(6,)`.
    delta_q_out : double*
        Output of shape `(6,)`.
    """
    cdef Py_ssize_t i, j
    cdef double sum_val

    for j in range(6):
        sum_val = 0.0
        for i in range(6):
            sum_val += J[i * 6 + j] * x[i]
        delta_q_out[j] = sum_val

# ==================================================================================================

cdef void compute_damped_least_squares(
    const double* jacobian_flat,
    const double* error,
    double damping,
    double* delta_q,
) noexcept nogil:
    """
    Solve the damped least squares problem for inverse kinematics.

    Computes the joint update delta_q by solving the damped normal equations:
    delta_q = J^T (J J^T + lambda^2 I)^{-1} e

    Instead of explicit matrix inversion, this function uses Cholesky decomposition
    to solve the linear system (J J^T + lambda^2 I) x = e, followed by
    delta_q = J^T x. This is numerically stable and highly optimized for
    small fixed-size matrices.

    Parameters
    ----------
    jacobian_flat : pointer to array of shape `(36,)`
        Flattened geometric Jacobian (6x6 matrix, row-major).
    error : pointer to array of shape `(6,)`
        Pose error vector.
    damping : double
        Damping factor lambda. Must be strictly positive to ensure the
        matrix (J J^T + lambda^2 I) is positive-definite.
    delta_q : pointer to array of shape `(6,)`
        Pre-allocated output array for the computed joint update.
    """
    cdef double lambda_sq = damping * damping
    
    # 1. Compute A = J * J^T + lambda^2 * I
    cdef double[6][6] A
    compute_jjt_plus_lambdaI(jacobian_flat, lambda_sq, &A)

    # 2. Cholesky decomposition: A = L * L^T
    cdef double[6][6] L
    cholesky_decomposition(A, &L)

    # 3. Forward substitution: L * y = error
    cdef double[6] y
    forward_substitution(L, error, y)

    # 4. Backward substitution: L^T * x = y
    cdef double[6] x
    backward_substitution(L, y, x)

    # 5. Compute delta_q = J^T * x
    compute_delta_q(jacobian_flat, x, delta_q)

# ==================================================================================================
