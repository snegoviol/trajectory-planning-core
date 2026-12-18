<!--    
    ================================================================================================
    
    Copyright (c) 2026 Ilya Snegov
    
    Dedicated to the public domain under the Creative Commons
    CC0 1.0 Universal Public Domain Dedication (the "Dedication").
    You may obtain a copy of the Dedication at
    
    https://creativecommons.org/publicdomain/zero/1.0/legalcode.en

    ================================================================================================
    docs/04-mathematical-formulation.md
    ================================================================================================
-->

# IV. Trajectory Planning Core: Mathematical Formulation

> *This document defines the mathematical foundations of the Trajectory Planning Core pipeline. It describes the input spaces, coordinate conventions, governing equations, and numerical methods used to resolve a target joint configuration and generate a dynamically feasible trajectory.*

<!--    
    ================================================================================================
-->

## 1. Problem Definition and Input Space

The Trajectory Planning Core generates a time-parameterized joint-space trajectory for a 6-DOF anthropomorphic serial manipulator.

Given an initial joint configuration and a target end-effector pose, the algorithm must:
1. Determine a joint configuration corresponding to the target Cartesian pose.
2. Construct a smooth joint-space path between the initial and target configurations.
3. Evaluate the joint torques required to execute this motion.
4. Adjust the trajectory duration until the evaluated trajectory satisfies the specified physical constraints at all discrete time nodes.

### Mathematical Input Space

The manipulator configuration is represented by the joint vector in a coordinate representation of the configuration space:

$$ q = \begin{bmatrix} q_1 & q_2 & \cdots & q_6 \end{bmatrix}^T \in \mathcal{Q} \subseteq \mathbb{R}^6 $$

where $\mathcal{Q}$ is bounded by box constraints $q_{\min} \leq q \leq q_{\max}$.

The target end-effector pose belongs to the Special Euclidean Group, defined as the semidirect product of the rotation group and translation space:

$$ T_{\text{target}} = \begin{bmatrix} R_{\text{target}} & p_{\text{target}} \\ 0 & 1 \end{bmatrix} \in SE(3) = SO(3) \ltimes \mathbb{R}^3 $$

where $R_{\text{target}} \in SO(3)$ and $p_{\text{target}} \in \mathbb{R}^3$.

The rigid-body dynamics parameters are defined by:

$$ \Theta_{\text{dyn}} = \left\{ m_i,\ p_{c,i},\ I_i \right\}_{i=1}^{6} $$

where $m_i > 0$ is the link mass, $p_{c,i} \in \mathbb{R}^3$ is the center-of-mass position relative to the corresponding link frame $i$, and $I_i \in \mathbb{R}^{3 \times 3}$ is the rotational inertia tensor expressed in that same local frame $i$ (symmetric and positive-definite).

The complete planning input is the tuple:

$$ \mathcal{I} = \left( q_{\text{init}}, T_{\text{target}}, \theta_{\text{DH}}, C, \Theta_{\text{dyn}}, g, T_{\text{guess}}, N, \gamma \right) $$

The Denavit–Hartenberg parameter matrix is $\theta_{\text{DH}} \in \mathbb{R}^{6 \times 3}$, where each row contains $[a_i, d_i, \alpha_i]$.

The joint constraint matrix is $C \in \mathbb{R}^{6 \times 8}$, with columns representing signed interval limits for each joint $i$:

$$ C_i = \begin{bmatrix} q_{\min,i} & q_{\max,i} & \dot{q}_{\min,i} & \dot{q}_{\max,i} & \ddot{q}_{\min,i} & \ddot{q}_{\max,i} & \tau_{\min,i} & \tau_{\max,i} \end{bmatrix} $$

*Note: These bounds are not assumed to be symmetric around zero.*

The remaining parameters are:
- $g \in \mathbb{R}^3$: Gravitational acceleration vector in the base frame.
- $T_{\text{guess}} > 0$: Initial trajectory duration guess.
- $N \geq 1$: Number of trajectory intervals (yielding $N+1$ discrete time nodes).
- $\gamma > 1$: Time-scaling safety margin.

<!--    
    ================================================================================================
-->

## 2. Forward Kinematics

Forward kinematics determines the end-effector pose corresponding to a given joint configuration. The manipulator is represented as a serial chain of six revolute joints using the standard Denavit–Hartenberg convention.

For joint $i$, the homogeneous transformation matrix from frame $i$ to frame $i-1$ is:

$$ {}^{i-1}T_i = \begin{bmatrix} 
\cos q_i & -\sin q_i \cos \alpha_i & \sin q_i \sin \alpha_i & a_i \cos q_i \\
\sin q_i & \cos q_i \cos \alpha_i & -\cos q_i \sin \alpha_i & a_i \sin q_i \\
0 & \sin \alpha_i & \cos \alpha_i & d_i \\
0 & 0 & 0 & 1 
\end{bmatrix} $$

The transformation from the base frame to the end-effector frame is obtained by sequential multiplication:

$$ {}^0T_6(q) = {}^0T_1 \cdot {}^1T_2 \cdots {}^5T_6 = \begin{bmatrix} R(q) & p(q) \\ 0 & 1 \end{bmatrix} $$

<!--    
    ================================================================================================
-->

## 3. Inverse Kinematics (Damped Least Squares)

Inverse kinematics determines the joint configuration required to achieve the specified Cartesian end-effector pose. The problem is formulated as finding $q_{\text{target}}$ such that $FK(q_{\text{target}}) \approx T_{\text{target}}$, solved iteratively using the Damped Least Squares (DLS) method.

### Pose Error Formulation
At each iteration, forward kinematics provides the current pose $T_{\text{current}}$. 
The translational error in the base frame is:

$$ e_p = p_{\text{target}} - p_{\text{current}} $$

The orientation error is calculated from the relative rotation in the base frame:

$$ R_{\text{err}} = R_{\text{target}} R_{\text{current}}^T $$

The corresponding rotation vector $e_R \in \mathbb{R}^3$ is obtained via the matrix logarithm $\operatorname{Log}: SO(3) \rightarrow \mathfrak{so}(3)$. The rotation angle is:

$$ \theta = \arccos\left( \operatorname{clamp}\left( \frac{\operatorname{tr}(R_{\text{err}}) - 1}{2}, -1, 1 \right) \right) $$

For $\theta < 10^{-6}$, a small-angle approximation is used. For $\theta$ near $\pi$, specialized numerical handling is required to avoid the $0/0$ singularity in the standard axis-angle extraction.

The combined pose error is $e = [e_p^T, e_R^T]^T \in \mathbb{R}^6$. *Note: This vector combines meters and radians; its Euclidean norm implies an implicit weighting between positional and orientational accuracy.*

### Geometric Jacobian and DLS Update
The geometric Jacobian $J(q) \in \mathbb{R}^{6 \times 6}$ relates joint velocities to end-effector spatial velocity. For revolute joints, the $i$-th column is:

$$ J_i = \begin{bmatrix} z_{i-1} \times (p_{\text{end}} - p_{i-1}) \\ z_{i-1} \end{bmatrix} $$

where $z_{i-1}$ and $p_{i-1}$ are the joint axis and position expressed in the base frame.

To improve numerical stability near singular configurations, DLS solves the regularized optimization problem $\min_{\Delta q} \|J \Delta q - e\|^2 + \lambda^2 \|\Delta q\|^2$, yielding:

$$ \Delta q = J^T (J J^T + \lambda^2 I)^{-1} e $$

Instead of explicit inversion, the system $A x = e$ is solved via Cholesky decomposition ($A = L L^T$, where $A = J J^T + \lambda^2 I$), followed by $\Delta q = J^T x$.

The configuration is updated and projected onto the valid joint space:

$$ q_{k+1} = \operatorname{clamp}(q_k + \Delta q, q_{\min}, q_{\max}) $$

*Note: Simple clamping ensures intermediate steps remain within bounds but does not guarantee global convergence to the target pose if the path is obstructed by joint limits.*

<!--    
    ================================================================================================
-->

## 4. Trajectory Interpolation

Once $q_{\text{target}}$ is determined, the algorithm constructs a smooth joint-space path. The path is parameterized by a scalar quintic polynomial, ensuring zero joint velocity and acceleration at both endpoints (rest-to-rest motion).

### Quintic Time Scaling
A normalized time variable is defined as $\tau = t / T \in [0, 1]$. The scalar interpolation function and its derivatives are:

$$ s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5 $$

$$ s'(\tau) = 30\tau^2 - 60\tau^3 + 30\tau^4 $$

$$ s''(\tau) = 60\tau - 180\tau^2 + 120\tau^3 $$

This polynomial satisfies $s(0)=0, s(1)=1$ and $s'(0)=s'(1)=s''(0)=s''(1)=0$. 

### Joint-Space Path and Analytical Bounds
Let $\Delta q = q_{\text{target}} - q_{\text{init}}$. By the chain rule, the physical kinematic profiles are:

$$ q(t) = q_{\text{init}} + \Delta q \cdot s(\tau) $$

$$ \dot{q}(t) = \frac{\Delta q}{T} s'(\tau) $$

$$ \ddot{q}(t) = \frac{\Delta q}{T^2} s''(\tau) $$

The quintic polynomial provides useful analytical bounds for the normalized derivatives:

$$ \max_{\tau \in [0,1]} |s'(\tau)| = \frac{15}{8}, \quad \max_{\tau \in [0,1]} |s''(\tau)| = \frac{10\sqrt{3}}{3} $$

Consequently, the maximum absolute velocity and acceleration for any joint $i$ can be bounded analytically:

$$ \max |\dot{q}_i| = \frac{15}{8} \frac{|\Delta q_i|}{T}, \quad \max |\ddot{q}_i| = \frac{10\sqrt{3}}{3} \frac{|\Delta q_i|}{T^2} $$

*Note: While the polynomial is $C^2$ continuous within the segment, the jerk $s'''(\tau)$ is non-zero at the boundaries ($\pm 60$), meaning concatenation with stationary periods introduces a jerk discontinuity.*

<!--    
    ================================================================================================
-->

## 5. Inverse Dynamics (Recursive Newton-Euler Algorithm)

Inverse dynamics evaluates the joint torques required to produce a specified $(q, \dot{q}, \ddot{q})$. The Recursive Newton-Euler Algorithm (RNEA) computes this in $O(n)$ time via a forward kinematic recursion and a backward force/moment recursion.

The manipulator dynamics follow the standard rigid-body equation:

$$ \tau = M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) $$

RNEA evaluates this directly without explicitly constructing $M(q)$ or $C(q, \dot{q})$.

*Critical Convention: In the following equations, all vectors participating in a cross product or matrix multiplication must be expressed in the same coordinate frame. We denote quantities expressed in frame $i$ with a leading superscript ${}^i(\cdot)$.*

### Forward Recursion (Base to End-Effector)
Initialize base acceleration to account for gravity: ${}^0\dot{v}_0 = -g$, ${}^0\omega_0 = 0$, ${}^0\dot{\omega}_0 = 0$.

For $i = 1 \dots 6$:
1. Angular velocity: ${}^i\omega_i = {}^iR_{i-1} {}^{i-1}\omega_{i-1} + z_i \dot{q}_i$
2. Angular acceleration: ${}^i\dot{\omega}_i = {}^iR_{i-1} {}^{i-1}\dot{\omega}_{i-1} + z_i \ddot{q}_i + ({}^iR_{i-1} {}^{i-1}\omega_{i-1}) \times (z_i \dot{q}_i)$
3. Link origin acceleration: ${}^i\dot{v}_i = {}^iR_{i-1} \left( {}^{i-1}\dot{v}_{i-1} + {}^{i-1}\dot{\omega}_{i-1} \times {}^{i-1}p_i + {}^{i-1}\omega_{i-1} \times ({}^{i-1}\omega_{i-1} \times {}^{i-1}p_i) \right)$
4. Center-of-mass acceleration: ${}^i\dot{v}_{c,i} = {}^i\dot{v}_i + {}^i\dot{\omega}_i \times {}^ip_{c,i} + {}^i\omega_i \times ({}^i\omega_i \times {}^ip_{c,i})$

### Backward Recursion (End-Effector to Base)
Initialize end-effector external force/moment: ${}^7f_7 = 0$, ${}^7n_7 = 0$.

For $i = 6 \dots 1$:
1. Inertial force: ${}^iF_i = m_i {}^i\dot{v}_{c,i}$
2. Inertial moment about CoM: ${}^iN_{c,i} = I_i {}^i\dot{\omega}_i + {}^i\omega_i \times (I_i {}^i\omega_i)$
3. Total force transmitted: ${}^if_i = {}^{i+1}R_i^T {}^{i+1}f_{i+1} + {}^iF_i$
4. Total moment transmitted: ${}^in_i = {}^{i+1}R_i^T {}^{i+1}n_{i+1} + {}^iN_{c,i} + {}^ip_{c,i} \times {}^iF_i + {}^ip_i \times ({}^{i+1}R_i^T {}^{i+1}f_{i+1})$
5. Joint torque extraction: $\tau_i = {}^in_i \cdot z_i$

<!--    
    ================================================================================================
-->

## 6. Trajectory Feasibility Evaluation

The algorithm checks whether the generated trajectory satisfies the specified joint constraints at every discrete time node $k$.

### Constraint Representation
For each joint $i$, the permitted signed intervals are strictly enforced:

$$ q_{\min,i} \leq q_{i,k} \leq q_{\max,i} $$

$$ \dot{q}_{\min,i} \leq \dot{q}_{i,k} \leq \dot{q}_{\max,i} $$

$$ \ddot{q}_{\min,i} \leq \ddot{q}_{i,k} \leq \ddot{q}_{\max,i} $$

$$ \tau_{\min,i} \leq \tau_{i,k} \leq \tau_{\max,i} $$

### Violation Metric
Position constraints are checked via strict inequalities; they are independent of time scaling. If $q_{\text{init}}$ and $q_{\text{target}}$ are within bounds, the quintic interpolation guarantees the entire path remains within bounds.

For velocity, acceleration, and torque, a normalized violation ratio is computed. For a generic quantity $x$ with bounds $[x_{\min}, x_{\max}]$, if $x > x_{\max}$ (assuming $x_{\max} > 0$), the violation ratio is $r = x / x_{\max}$. A similar check applies for lower bound violations. 

The maximum violation across all nodes, joints, and dynamic categories is denoted as $v_{\max}$. A value of $v_{\max} \leq 1.0$ indicates feasibility at the sampled nodes.

*Note: Discrete evaluation does not formally guarantee continuous-time feasibility between nodes, though the analytical bounds of the quintic polynomial provide strong guarantees for kinematics. Dynamic feasibility relies on sufficiently dense sampling ($N$).*

<!--    
    ================================================================================================
-->

## 7. Kinodynamic Time Scaling

The final stage adjusts the trajectory duration to obtain a dynamically feasible motion. The geometric joint-space path remains unchanged; only its time parameterization is modified.

### Time Scaling Physics
Let the original duration be $T$, and the new duration be $T_{\text{new}} = c T$ (where $c > 1$ slows the motion). The kinematic quantities scale as:

$$ \dot{q}_{\text{new}}(t) = \frac{1}{c} \dot{q}\left(\frac{t}{c}\right), \quad \ddot{q}_{\text{new}}(t) = \frac{1}{c^2} \ddot{q}\left(\frac{t}{c}\right) $$

Crucially, the joint torque does **not** scale uniformly. Substituting into the dynamics equation:

$$ \tau_{\text{new}}(t) = \frac{1}{c^2} \left[ M(q)\ddot{q} + C(q, \dot{q})\dot{q} \right] + g(q) $$

The inertial and Coriolis/centrifugal components scale by $1/c^2$, but the **gravitational component $g(q)$ remains invariant**.

### Iterative Scaling Heuristic
The algorithm uses the following update rule when $v_{\max} > 1.0$:

$$ T_{\text{new}} = T \cdot \sqrt{v_{\max}} \cdot \gamma $$

**Mathematical Interpretation and Limitations:**
1. This heuristic is primarily derived from the $1/c^2$ scaling of acceleration and inertial torques. If $v_{\max}$ is driven by an acceleration violation of $1.44$, scaling $T$ by $\sqrt{1.44} = 1.2$ will exactly reduce that acceleration to the limit.
2. Because velocity scales linearly ($1/c$), the safety margin $\gamma > 1$ helps absorb discrepancies from velocity violations.
3. **Static Infeasibility:** If a configuration is statically infeasible (i.e., the gravity torque $g(q)$ alone exceeds $\tau_{\max}$), no amount of time scaling ($c \rightarrow \infty$) will resolve the violation. The algorithm will eventually hit `max_scaling_iterations` and fail, which is the mathematically correct behavior for an unreachable dynamic state.

<!--    
    ================================================================================================
-->

## 8. Final Trajectory Representation

Upon successful convergence, the pipeline outputs a time-parameterized trajectory tuple:

$$ \mathcal{T} = \left( \mathbf{t}, \mathbf{Q}, \dot{\mathbf{Q}}, \ddot{\mathbf{Q}}, \boldsymbol{\Tau} \right) $$

- $\mathbf{t} \in \mathbb{R}^{N+1}$: Strictly increasing time grid with $t_0 = 0$ and $t_N = T_{\text{final}}$.
- $\mathbf{Q}, \dot{\mathbf{Q}}, \ddot{\mathbf{Q}}, \boldsymbol{\Tau} \in \mathbb{R}^{(N+1) \times 6}$: Matrices where row $k$ contains the joint states at time $t_k$.

All output arrays are guaranteed to be finite, C-contiguous in memory, and strictly satisfy all evaluated constraints in $C$ at the discrete time nodes.

<!--    
    ================================================================================================
-->
