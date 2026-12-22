<!--    
    ================================================================================================
    
    Copyright (c) 2026 Ilya Snegov
    
    Dedicated to the public domain under the Creative Commons
    CC0 1.0 Universal Public Domain Dedication (the "Dedication").
    You may obtain a copy of the Dedication at
    
    https://creativecommons.org/publicdomain/zero/1.0/legalcode.en

    ================================================================================================
    docs/02-algorithmic-rationale.md
    ================================================================================================
-->

# II. Algorithmic Choices and Mathematical Rationale

> *This document details the specific mathematical algorithms and numerical methods selected for 
the Trajectory Planning Core. It explains the rationale behind each choice, contrasting the selected 
approach with viable alternatives, and demonstrates how each decision aligns with the project's 
functional and non-functional requirements.*

<!--    
    ================================================================================================
-->

## 1. Forward Kinematics: Denavit-Hartenberg Convention

**The Choice:** Standard Denavit-Hartenberg (DH) parameters combined with sequential $4 \times 4$ 
homogeneous transformation matrix multiplication.

**Rationale:** 
Unlike Inverse Kinematics, Forward Kinematics (FK) for a serial manipulator is a deterministic mapping 
from joint configurations to end-effector poses. For a given robot model and joint configuration, 
the resulting pose is uniquely determined. Therefore, the primary design decision lies in representation 
and computational efficiency rather than algorithmic convergence.

The DH convention was selected because it provides a compact and standardized parameterization 
($a_i, d_i, \alpha_i$, and $\theta_i$) for serial manipulator kinematics. To satisfy **NFR‑1** (High Performance), 
the implementation avoids redundant trigonometric calculations. As seen in `precompute_dh_workspace`, 
the $\sin$ and $\cos$ of the variable joint angles are computed once per IK iteration and stored in a flat, 
cache-friendly array, while constant geometric parameters are accessed directly. The subsequent $4 \times 4$ 
matrix multiplications in `compute_forward_kinematics` are expressly unrolled and optimized, 
avoiding the overhead of generic matrix multiplication libraries.

The *standard* (distal) variant of the convention is used throughout the project: the axis of joint $i$ 
is $z_{i-1}$. The same convention is used by the Jacobian and by the inverse dynamics, so all of them 
describe one and the same kinematic chain.

<!--    
    ================================================================================================
-->

## 2. Inverse Kinematics: Iterative Damped Least Squares

**The Choice:** Numerical Inverse Kinematics using the Damped Least Squares (DLS) method, a variant of the Levenberg-Marquardt algorithm.

**Alternatives Considered:** Analytical (closed-form) Inverse Kinematics (e.g., Pieper’s method for manipulators with a spherical wrist).

**Rationale:**
While analytical IK can be computationally faster for specific robot geometries, it is highly brittle. 
It requires the robot to have a very specific geometric structure (e.g., three consecutive intersecting joint axes). 
Even for an anthropomorphic arm that theoretically possesses a spherical wrist, an analytical solution:
1. Does not generalize well if the DH parameters change slightly.
2. Requires complex, branching logic to handle multiple valid configurations (e.g., "elbow up" vs. "elbow down").
3. Requires special handling of degenerate configurations and singular geometric cases.
4. Does not naturally incorporate joint position limits during the solving process.

Damped Least Squares was chosen because it provides a numerically robust and broadly applicable iterative IK approach. Unlike analytical methods, it does not require a specific geometric structure, and its damping term improves numerical stability near kinematic singularities. However, it is important to note that convergence is not guaranteed and depends on the initial configuration, damping strategy, and target pose.

By solving the damped normal equations:
$$ \Delta q = J^T (J J^T + \lambda^2 I)^{-1} e $$
the damping factor $\lambda$ acts as a regularization term, preventing the joint update $\Delta q$ from exploding when the Jacobian $J$ becomes ill-conditioned. 

After each update, a joint angle that left its limits is first shifted by $2\pi$, if the shifted value 
is admissible, because it describes the same physical configuration. Only if no such value exists is the angle 
clamped to the nearest limit. This ensures that all intermediate configurations remain within the specified 
joint ranges, and avoids pinning the solver to a limit when an equivalent angle inside the range exists. 
The strategy remains simple: it does not guarantee IK convergence or the existence of a feasible solution, 
and the solver can stop in a local minimum caused by joint limits or singularities. For this reason, a failure 
to converge is reported to the caller as an explicit error instead of an approximate result. The solver is 
effective for well-conditioned point-to-point motions, and its success rate on random reachable targets is 
reported in the performance benchmarks.

The pose error $e$ combines two independent parts: the position difference and the rotation vector, i.e. 
the logarithmic map of $SO(3)$ applied to the relative rotation $R_{target} R_{current}^T$. The relative 
rotation is defined in the base frame, ensuring consistency with the base-frame geometric Jacobian used 
in the solver. This is a deliberate simplification of the full $SE(3)$ logarithm: the six-dimensional error 
is exactly what the geometric Jacobian maps joint velocities to, so no additional Jacobian conversion is required.

The logarithmic map needs care for rotations close to $\pi$. There the skew-symmetric part of the 
rotation matrix, from which the axis is usually extracted, vanishes, and the error would incorrectly look like zero, 
making the solver report convergence at a pose that is rotated by half a turn. Therefore, the rotation angle is 
computed with `atan2` from both its sine and cosine, and close to $\pi$ the axis is extracted from the 
symmetric part of the matrix, with its sign chosen to agree with the skew-symmetric part.

The solver stops when the Euclidean norm of the pose error is below the tolerance. Since the error mixes meters 
and radians, the tolerance is a single combined threshold and not a separate accuracy for position and orientation.

<!--    
    ================================================================================================
-->

## 3. Linear System Solver: Cholesky Decomposition

**The Choice:** Cholesky decomposition to solve the linear system $(J J^T + \lambda^2 I) x = e$.

**Alternatives Considered:** Singular Value Decomposition (SVD), QR decomposition, or explicit matrix inversion.

**Rationale:**
To satisfy **NFR‑1** and **NFR‑2** (From-Scratch Implementation), the solver must be both fast and self-contained. 
The matrix $A = J J^T + \lambda^2 I$ is, by construction, strictly symmetric and positive-definite (the $\lambda^2 I$ term guarantees all eigenvalues are strictly greater than zero for $\lambda > 0$).

For symmetric positive-definite matrices, Cholesky decomposition ($A = L L^T$) is the optimum choice. 
It requires approximately half the floating-point operations of LU factorization for dense matrices of comparable dimensions. It is also computationally cheaper than a full SVD in typical implementations, making it a natural choice for this small ($6 \times 6$) system. 

Given the fixed, small dimension of the matrix, the explicit, unrolled implementation of Cholesky in `damped_least_squares.pyx` provides near-optimal machine-level performance without relying on external LAPACK/BLAS libraries. A minor numerical safeguard is applied during decomposition to prevent `NaN` propagation in extreme numerical edge cases: if the value under the square root of a diagonal element is not greater than `1e-12`, that element of $L$ is set to the small constant `1e-6`. This is distinct from the mathematical regularization provided by $\lambda^2 I$, which is what normally keeps the matrix well-conditioned.

<!--    
    ================================================================================================
-->

## 4. Kinematic Interpolation: Quintic Polynomial

**The Choice:** Quintic (5th-degree) polynomial interpolation for joint trajectories.

**Alternatives Considered:** Linear interpolation, Cubic polynomials, or B-Splines.

**Rationale:**
As explicitly dictated by **FR‑5** (rest-to-rest motion profile), the trajectory must fulfill exactly **six boundary conditions**: initial and final position, initial and final velocity (set to zero), and initial and final acceleration (set to zero).

A quintic (5th-degree) polynomial is the mathematically minimal degree capable of satisfying these six constraints simultaneously. Lower-degree alternatives fail to meet the physical requirements:
- **Linear interpolation** produces discontinuous velocity at the segment boundaries when combined with rest-to-rest conditions. In the idealized model, these velocity jumps correspond to impulsive accelerations, making the resulting motion physically unsuitable for direct execution.
- **Cubic polynomials** can satisfy position and velocity boundary conditions, but they generally cannot enforce zero acceleration at both endpoints. Consequently, concatenating such segments with stationary periods introduces acceleration discontinuities, resulting in abrupt changes in commanded torque and potentially exciting mechanical vibrations.

By utilizing the normalized time parameter $\tau = t / T$, the basis function is defined as:
$$ s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5 $$
Its first and second derivatives vanish at both endpoints ($\tau=0$ and $\tau=1$), allowing the trajectory to be joined with stationary periods with $C^2$ continuity (continuous position, velocity, and acceleration).

Furthermore, this kinematic choice perfectly aligns with the physical reality of the robot. Under the assumed rigid-body inverse dynamics model, because $\dot{q}=0$ and $\ddot{q}=0$ at the boundaries, the dynamics equation $\tau = M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q)$ naturally simplifies to $\tau = g(q)$ at the start and end points. This ensures the robot generates the exact gravity-compensation torque required to hold the pose statically, without requiring any artificial or unphysical forcing of the torque to zero.

**Closed-form extrema.** A joint moves as $q(t) = q_0 + \Delta q \cdot s(t/T)$, so the peaks of its velocity and 
acceleration are fully determined by the extrema of the basis function:
$$ s'(\tau) = 30\tau^2(1-\tau)^2, \qquad s''(\tau) = 60\tau(1-\tau)(1-2\tau) $$
- The velocity peak is reached at $\tau = 1/2$: $\max |s'| = 15/8$.
- The acceleration peaks are reached at $\tau = (3 \pm \sqrt{3})/6$: $\max |s''| = 10/\sqrt{3} \approx 5.77$. 
The acceleration has the same magnitude with both signs, first accelerating the joint and then braking it.

Consequently, for a joint with the displacement $\Delta q$ the velocity and acceleration limits translate into 
exact lower bounds on the duration:
$$ T \ge \frac{15}{8} \cdot \frac{|\Delta q|}{v_{lim}}, \qquad T \ge \sqrt{\frac{10}{\sqrt{3}} \cdot \frac{|\Delta q|}{a_{lim}}} $$
Here $v_{lim}$ is the velocity limit in the direction of motion (the upper bound for a positive $\Delta q$, 
the negated lower bound for a negative one), and $a_{lim}$ is the stricter of the two acceleration bounds, 
because both signs occur. The largest bound over all joints is used as the minimal duration. 
If a required limit is zero, no finite duration exists and the request is rejected.

This replaces searching for these violations iteratively. Velocity and acceleration limits are then satisfied 
over the *whole* trajectory, not only at the discrete nodes. 
The position limits also need no iteration: since $s$ is monotonic on $[0, 1]$, every joint moves between two 
positions that lie within their limits and never leaves them.

<!--    
    ================================================================================================
-->

## 5. Inverse Dynamics: Recursive Newton-Euler Algorithm (RNEA)

**The Choice:** $O(n)$ Recursive Newton-Euler Algorithm.

**Alternatives Considered:** Explicitly constructing the manipulator's mass matrix $M(q)$, Coriolis/centrifugal matrix $C(q, \dot{q})$, and gravity vector $g(q)$ to evaluate the inverse dynamics equation.

**Rationale:**
While the Euler-Lagrange formulation is fundamental to robotics, explicitly constructing and storing the full dynamic matrices requires computing intermediate quantities that are unnecessary when only the resulting joint torques are needed for a given state $(q, \dot{q}, \ddot{q})$.

The RNEA, conversely, computes the necessary joint torques $\tau$ in strict $O(n)$ time through two passes. 
Let $R_i$ be the rotation of frame $i$ into frame $i-1$ and $p_i$ the vector between their origins, 
expressed in frame $i$, so that for the standard DH convention $p_i = [a_i,\ d_i \sin\alpha_i,\ d_i \cos\alpha_i]^T$:
1. **Forward Pass:** Propagates angular velocities, angular accelerations, and linear accelerations through the manipulator's kinematic chain, while incorporating gravity through the base acceleration ($\dot{v}_0 = -g$). The joint motion is added about the axis $z_{i-1}$ *before* the vector is rotated into frame $i$:
$$ \omega_i = R_i^T(\omega_{i-1} + z\,\dot{q}_i), \qquad \dot{\omega}_i = R_i^T(\dot{\omega}_{i-1} + z\,\ddot{q}_i + \omega_{i-1} \times z\,\dot{q}_i) $$
From these, the inertial force $F_i = m_i \dot{v}_{c,i}$ and moment $N_i = I_i \dot{\omega}_i + \omega_i \times I_i \omega_i$ of every link are computed at its center of mass $r_i$.
2. **Backward Pass:** Propagates forces and moments from the end-effector back to the base, extracting the required joint torque at each step. The moment of the following links is transferred to the origin of frame $i-1$, and therefore includes the lever arms of all forces:
$$ f_i = R_{i+1} f_{i+1} + F_i, \qquad n_i = R_{i+1} n_{i+1} + p_i \times (R_{i+1} f_{i+1}) + (p_i + r_i) \times F_i + N_i $$
The joint torque is the projection of $n_i$ onto the joint axis, which in frame $i$ is $[0,\ \sin\alpha_i,\ \cos\alpha_i]^T$.

Crucially, because the torque at each time node is wholly independent of other time nodes, the RNEA evaluation is embarrassingly parallel. For sufficiently large trajectories, this independence allows the inverse dynamics evaluations to be efficiently parallelized using OpenMP `prange` in `compute_kinodynamic_trajectory`, evaluating the trajectory nodes simultaneously across multiple CPU cores. For short trajectories the loop is too small to gain much, and the fixed cost of a request dominates the total time, as shown in the performance benchmarks.

<!--    
    ================================================================================================
-->

## 6. Kinodynamic Time Scaling: Closed-Form Bound and Iterative Rescaling

**The Choice:** A two-stage procedure.
1. Velocity and acceleration limits are resolved in closed form, as a lower bound on the duration (see the quintic section above).
2. The remaining dynamic limits, the joint torques, are resolved by iterative time scaling based upon the maximum constraint violation ratio $\rho$:
$$ T_{new} = T_{old} \cdot \sqrt{\rho} \cdot \text{safety}_\text{margin} $$

**Alternatives Considered:** Time-Optimal Path Parameterization via Reachability Analysis (TOPP-RA) or other convex optimization formulations.

**Rationale:**
TOPP-RA is an advanced method for computing time-optimal parameterizations of a prescribed geometric path under specified dynamic constraints. However, implementing such an approach requires substantially more complex numerical machinery, including reachability analysis and the solution of constrained optimization subproblems, which would violate **NFR‑2** (From-Scratch Implementation) and **NFR‑3** (Easy Buildability) by necessitating external solver dependencies.

The iterative scaling method is derived from the physics of kinematics. If a trajectory is scaled in time by a factor $c$ (i.e., $t' = c \cdot t$), then:
- Velocities scale by $1/c$.
- Accelerations (and consequently, inertial and Coriolis torques) scale by $1/c^2$.
- Gravity torque $g(q)$ remains invariant.

The torque of a joint is therefore $\tau = g + d / c^2$, where $d$ is the dynamic part (inertial and Coriolis terms) at the original duration. The feasibility check (`compute_trajectory_feasibility`) computes the maximum violation ratio $\rho$, i.e. the largest ratio of an absolute value to its limit, across all constraints. The limits are compared with the sign of the value: a positive value is compared with the upper bound, and a negative one with the negated lower bound. If $\rho > 1.0$ (e.g., a torque is 1.44 times the allowed limit), scaling the duration by $\sqrt{\rho}$ (e.g., $\sqrt{1.44} = 1.2$) divides the dynamic part by exactly $\rho$.

*Note on the heuristic:* the factor $\sqrt{\rho}$ would bring the torque exactly to the limit if gravity were absent. 
With gravity, only the dynamic part shrinks, so the torque is reduced by *less* than the factor $\rho$ when it has the same sign as gravity, and the iteration has to repeat. 
The excess over the limit shrinks with every iteration, so the process converges in practice when the limit lies above the static (gravity-only) torque along the whole path. The `safety_margin`, which must be at least `1.0`, shortens this process by overshooting slightly. 
A margin below `1.0` would shrink the duration after scaling and is therefore rejected.

*Note on infeasible requests:* the torque at the first and the last node is purely gravitational, 
because velocity and acceleration vanish there, and it does not depend on the duration. If it exceeds a limit, no amount of time scaling can resolve the violation. 
This case is detected at once and reported as a request that is infeasible at any duration, instead of spending the iteration budget. 
A static torque that exceeds its limit only in the middle of the path is not detected in advance, and appears as a scaling that does not converge within the allowed number of iterations. 
Torque limits are also checked only at the discrete nodes of the trajectory.

While this method does not guarantee the absolute global minimum time and convergence is not guaranteed for all constraint configurations, it is computationally trivial, avoids external trajectory optimization dependencies, and, because velocity and acceleration are already handled exactly, only has to deal with the torques. This perfectly aligns with the project's goal of being a clear, demonstrative reference implementation.

<!--    
    ================================================================================================
-->
