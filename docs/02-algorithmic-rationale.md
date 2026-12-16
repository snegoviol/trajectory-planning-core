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

# II.‍‍ Trajectory Planning Core: Algorithmic Choices and Mathematical Rationale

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
the damping factor $\lambda$ acts as a regularization term, preventing the joint update $\Delta q$ from exploding when the Jacobian $J$ becomes ill-conditioned. Joint positions are clamped to their physical limits after each update, ensuring that all intermediate configurations remain within the specified joint ranges. While this simple strategy does not guarantee IK convergence or the existence of a feasible solution, it is highly effective for well-conditioned point-to-point motions. 

The pose error $e$ is computed using the logarithmic map of $SE(3)$. This provides a geometrically consistent six-dimensional error representation. The relative transformation is defined in the base frame, ensuring consistency with the base-frame geometric Jacobian used in the solver.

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

Given the fixed, small dimension of the matrix, the explicit, unrolled implementation of Cholesky in `damped_least_squares.pyx` provides near-optimal machine-level performance without relying on external LAPACK/BLAS libraries. A minor numerical safeguard (a diagonal jitter of `1e-12`) is added during decomposition to prevent `NaN` propagation in extreme numerical edge cases, distinct from the mathematical regularization provided by $\lambda^2 I$.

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

<!--    
    ================================================================================================
-->

## 5. Inverse Dynamics: Recursive Newton-Euler Algorithm (RNEA)

**The Choice:** $O(n)$ Recursive Newton-Euler Algorithm.

**Alternatives Considered:** Explicitly constructing the manipulator's mass matrix $M(q)$, Coriolis/centrifugal matrix $C(q, \dot{q})$, and gravity vector $g(q)$ to evaluate the inverse dynamics equation.

**Rationale:**
While the Euler-Lagrange formulation is fundamental to robotics, explicitly constructing and storing the full dynamic matrices requires computing intermediate quantities that are unnecessary when only the resulting joint torques are needed for a given state $(q, \dot{q}, \ddot{q})$.

The RNEA, conversely, computes the necessary joint torques $\tau$ in strict $O(n)$ time through two passes:
1. **Forward Pass:** Propagates angular velocities, angular accelerations, and linear accelerations through the manipulator's kinematic chain, while incorporating gravity through the base acceleration ($\dot{v}_0 = -g$).
2. **Backward Pass:** Propagates forces and moments from the end-effector back to the base, extracting the required joint torque at each step.

Crucially, because the torque at each time node is wholly independent of other time nodes, the RNEA evaluation is embarrassingly parallel. For sufficiently large trajectories, this independence allows the inverse dynamics evaluations to be efficiently parallelized using OpenMP `prange` in `compute_kinodynamic_trajectory`, evaluating all trajectory nodes simultaneously across multiple CPU cores and drastically reducing wall-clock time.

<!--    
    ================================================================================================
-->

## 6. Kinodynamic Time Scaling: Iterative Heuristic Rescaling

**The Choice:** Iterative time scaling based upon the maximum constraint violation ratio, primarily targeting dynamic limits: 
$$ T_{new} = T_{old} \cdot \sqrt{v_{max}} \cdot \text{safety}_\text{margin} $$

**Alternatives Considered:** Time-Optimal Path Parameterization via Reachability Analysis (TOPP-RA) or other convex optimization formulations.

**Rationale:**
TOPP-RA is an advanced method for computing time-optimal parameterizations of a prescribed geometric path under specified dynamic constraints. However, implementing such an approach requires substantially more complex numerical machinery, including reachability analysis and the solution of constrained optimization subproblems, which would violate **NFR‑2** (From-Scratch Implementation) and **NFR‑3** (Easy Buildability) by necessitating external solver dependencies.

The iterative scaling method is derived from the physics of kinematics. If a trajectory is scaled in time by a factor $c$ (i.e., $t' = c \cdot t$), then:
- Velocities scale by $1/c$.
- Accelerations (and consequently, inertial and Coriolis torques) scale by $1/c^2$.
- Gravity torque $g(q)$ remains invariant.

The feasibility check (`compute_trajectory_feasibility`) computes the maximum violation ratio $v_{max}$ across all constraints. If $v_{max} > 1.0$ (e.g., an acceleration is 1.44 times the allowed limit), scaling the total duration by $\sqrt{v_{max}}$ (e.g., $\sqrt{1.44} = 1.2$) will exactly reduce that maximum acceleration-related violation by a factor of $1/1.44$, bringing it precisely to the limit. 

*Note on limitations:* Because velocity scales linearly ($1/c$) and gravity torque does not scale with time, the $\sqrt{v_{max}}$ heuristic is primarily driven by acceleration and inertial torque violations. The `safety_margin` helps absorb discrepancies from linear velocity scaling, and the iterative re-evaluation ensures convergence. It is important to note that if a configuration is statically infeasible (i.e., gravity torque alone exceeds the limit), no amount of time scaling will resolve the violation.

While this method does not guarantee the absolute global minimum time and convergence is not guaranteed for all constraint configurations, it is computationally trivial, avoids external trajectory optimization dependencies, and converges rapidly for typical feasible point-to-point motions, perfectly aligning with the project's goal of being a clear, demonstrative reference implementation.

<!--    
    ================================================================================================
-->
