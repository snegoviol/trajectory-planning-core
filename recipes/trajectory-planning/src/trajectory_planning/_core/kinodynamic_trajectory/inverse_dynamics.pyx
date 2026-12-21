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
# recipes/trajectory-planning/src/trajectory_planning/_core/kinodynamic_trajectory/inverse_dynamics.pyx
# ==================================================================================================

from libc.math cimport sin, cos

# ==================================================================================================

cdef inline void cross(const double* a, const double* b, double* out) noexcept nogil:
    """
    Compute the cross product `out = a x b`.

    Parameters
    ----------
    a : double*
        Left operand of shape `(3,)`.
    b : double*
        Right operand of shape `(3,)`.
    out : double*
        Output of shape `(3,)`. Must not alias `a` or `b`.
    """
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]

# ==================================================================================================

cdef inline void mul(const double* M, const double* x, double* out) noexcept nogil:
    """
    Compute the matrix-vector product `out = M x`.

    Parameters
    ----------
    M : double*
        Matrix of shape `(3, 3)`, row-major.
    x : double*
        Vector of shape `(3,)`.
    out : double*
        Output of shape `(3,)`. Must not alias `x`.
    """
    cdef int r
    for r in range(3):
        out[r] = M[3*r] * x[0] + M[3*r+1] * x[1] + M[3*r+2] * x[2]

# ==================================================================================================

cdef inline void mul_t(const double* M, const double* x, double* out) noexcept nogil:
    """
    Compute the matrix-vector product `out = M^T x`.

    Parameters
    ----------
    M : double*
        Matrix of shape `(3, 3)`, row-major.
    x : double*
        Vector of shape `(3,)`.
    out : double*
        Output of shape `(3,)`. Must not alias `x`.
    """
    cdef int r
    for r in range(3):
        out[r] = M[r] * x[0] + M[3+r] * x[1] + M[6+r] * x[2]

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
) noexcept nogil:
    """
    Compute joint torques with the recursive Newton-Euler algorithm.

    Parameters
    ----------
    joint_positions : double*
        Joint angles of shape `(6,)`.
    joint_velocities : double*
        Joint velocities of shape `(6,)`.
    joint_accelerations : double*
        Joint accelerations of shape `(6,)`.
    dh_parameters : double*
        Parameters `[a_i, d_i, alpha_i]` of shape `(6, 3)`, row-major.
    masses : double*
        Link masses of shape `(6,)`.
    centers_of_mass : double*
        Centers of mass of shape `(6, 3)`, each expressed in its link frame.
    inertia_tensors : double*
        Inertia tensors of shape `(6, 3, 3)` about the centers of mass, expressed
        in the link frames.
    gravity : double*
        Gravity vector of shape `(3,)` in the base frame.
    joint_torques : double*
        Output torques of shape `(6,)`.

    Notes
    -----
    The standard (distal) Denavit-Hartenberg convention is used, so joint `i`
    rotates about the axis `z_{i-1}`. With `R_i` rotating frame `i` into frame
    `i - 1` and `p_i` the vector between their origins expressed in frame `i`:

    - `p_i = [a_i, d_i sin(alpha_i), d_i cos(alpha_i)]`
    - the moment about the origin of frame `i - 1` is
      `n_i = R_{i+1} n_{i+1} + p_i x (R_{i+1} f_{i+1}) + (p_i + r_i) x F_i + N_i`
    - the torque is the projection of `n_i` on `z_{i-1}`

    Here `r_i` is the center of mass, `F_i` and `N_i` are the inertial force and
    moment of link `i`, and `f_i` is the force transmitted through joint `i`.
    Gravity enters as a base acceleration equal to `-gravity`.
    """
    cdef int i, k
    cdef double ct, st, ca, sa, a, d
    cdef double[54] R          # R_i: frame i -> frame i-1
    cdef double[18] p, F, N
    cdef double[3] w, wd, vd, t, u, s, vc, f, n, fc, nc
    cdef const double* c

    for k in range(3):
        w[k] = 0.0; wd[k] = 0.0; vd[k] = -gravity[k]

    for i in range(6):
        a = dh_parameters[3*i]; d = dh_parameters[3*i+1]
        ct = cos(joint_positions[i]); st = sin(joint_positions[i])
        ca = cos(dh_parameters[3*i+2]); sa = sin(dh_parameters[3*i+2])
        R[9*i+0] = ct;  R[9*i+1] = -st*ca; R[9*i+2] = st*sa
        R[9*i+3] = st;  R[9*i+4] = ct*ca;  R[9*i+5] = -ct*sa
        R[9*i+6] = 0.0; R[9*i+7] = sa;     R[9*i+8] = ca
        p[3*i] = a; p[3*i+1] = d*sa; p[3*i+2] = d*ca
        c = &centers_of_mass[3*i]

        # wd = R^T (wd + z*qdd + w x z*qd);  w = R^T (w + z*qd)
        t[0] = wd[0] + w[1]*joint_velocities[i]
        t[1] = wd[1] - w[0]*joint_velocities[i]
        t[2] = wd[2] + joint_accelerations[i]
        mul_t(&R[9*i], t, wd)
        t[0] = w[0]; t[1] = w[1]; t[2] = w[2] + joint_velocities[i]
        mul_t(&R[9*i], t, w)

        # vd = R^T vd + wd x p + w x (w x p)
        mul_t(&R[9*i], vd, t)
        cross(wd, &p[3*i], u)
        cross(w, &p[3*i], s)
        cross(w, s, vc)
        for k in range(3):
            vd[k] = t[k] + u[k] + vc[k]

        # F = m * a_com,  N = I wd + w x (I w)
        cross(wd, c, u)
        cross(w, c, s)
        cross(w, s, t)
        for k in range(3):
            F[3*i+k] = masses[i] * (vd[k] + u[k] + t[k])
        mul(&inertia_tensors[9*i], w, t)
        cross(w, t, u)
        mul(&inertia_tensors[9*i], wd, t)
        for k in range(3):
            N[3*i+k] = t[k] + u[k]

    for k in range(3):
        f[k] = 0.0; n[k] = 0.0

    for i in range(5, -1, -1):
        if i < 5:   # rotate wrench of the NEXT link into frame i
            mul(&R[9*(i+1)], f, fc)
            mul(&R[9*(i+1)], n, nc)
        else:
            for k in range(3):
                fc[k] = 0.0; nc[k] = 0.0
        for k in range(3):
            t[k] = p[3*i+k] + centers_of_mass[3*i+k]
        cross(&p[3*i], fc, u)
        cross(t, &F[3*i], s)
        for k in range(3):
            f[k] = fc[k] + F[3*i+k]
            n[k] = nc[k] + u[k] + s[k] + N[3*i+k]
        # projection on z_{i-1} expressed in frame i
        joint_torques[i] = n[1]*R[9*i+7] + n[2]*R[9*i+8]

# ==================================================================================================
