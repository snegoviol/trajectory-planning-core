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

# IV. Mathematical Formulation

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
4. Choose the trajectory duration so that the motion satisfies the specified physical constraints: velocity and acceleration limits over the whole trajectory, torque limits at all discrete time nodes, and position limits by construction.

### Mathematical Input Space

The manipulator configuration is represented by the joint vector in a coordinate representation of the configuration space:

$$ q = \begin{bmatrix} q_1 & q_2 & \cdots & q_6 \end{bmatrix}^T \in \mathcal{Q} \subseteq \mathbb{R}^6 $$

where $\mathcal{Q}$ is bounded by box constraints $q_{\min} \leq q \leq q_{\max}$.

The target end-effector pose belongs to the Special Euclidean Group, defined as the semidirect product of the rotation group and translation space:

$$ T_{\text{target}} = \begin{bmatrix} R_{\text{target}} & p_{\text{target}} \\ 0 & 1 \end{bmatrix} \in SE(3) = SO(3) \ltimes \mathbb{R}^3 $$

where $R_{\text{target}} \in SO(3)$ and $p_{\text{target}} \in \mathbb{R}^3$.

The rigid-body dynamics parameters are defined by:

$$ \Theta_{\text{dyn}} = \left\{ m_i,\ p_{c,i},\ I_i \right\}_{i=1}^{6} $$

where $m_i > 0$ is the link mass, $p_{c,i} \in \mathbb{R}^3$ is the center-of-mass position relative to the corresponding link frame $i$, and $I_i \in \mathbb{R}^{3 \times 3}$ is the rotational inertia tensor about the center of mass, expressed in that same local frame $i$ (symmetric and positive-definite).

The complete planning input is the tuple:

$$ \mathcal{I} = \left( q_{\text{init}}, T_{\text{target}}, \theta_{\text{DH}}, C, \Theta_{\text{dyn}}, g, T_{\min}, N, \gamma \right) $$

The Denavit–Hartenberg parameter matrix is $\theta_{\text{DH}} \in \mathbb{R}^{6 \times 3}$, where each row contains $[a_i, d_i, \alpha_i]$.

The joint constraint matrix is $C \in \mathbb{R}^{6 \times 8}$, with columns representing signed interval limits for each joint $i$:

$$ C_i = \begin{bmatrix} q_{\min,i} & q_{\max,i} & \dot{q}_{\min,i} & \dot{q}_{\max,i} & \ddot{q}_{\min,i} & \ddot{q}_{\max,i} & \tau_{\min,i} & \tau_{\max,i} \end{bmatrix} $$

*Note: These bounds are not assumed to be symmetric around zero. The velocity, acceleration, and torque intervals must contain $0$, and the initial configuration must satisfy $q_{\min} \leq q_{\text{init}} \leq q_{\max}$.*

The remaining parameters are:
- $g \in \mathbb{R}^3$: Gravitational acceleration vector in the base frame.
- $T_{\min} > 0$: Lower bound of the trajectory duration. The algorithm may only increase it.
- $N \geq 1$: Number of trajectory intervals (yielding $N+1$ discrete time nodes).
- $\gamma \geq 1$: Time-scaling safety margin.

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

In this convention joint $i$ rotates about the axis $z_{i-1}$, which has the coordinates $z_0 = \begin{bmatrix} 0 & 0 & 1 \end{bmatrix}^T$ in frame $i-1$.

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

The corresponding rotation vector $e_R \in \mathbb{R}^3$ is obtained via the matrix logarithm $\operatorname{Log}: SO(3) \rightarrow \mathfrak{so}(3)$. Let 

$$ v = \begin{bmatrix} R_{32} - R_{23} \\ R_{13} - R_{31} \\ R_{21} - R_{12} \end{bmatrix} $$

be the vector of the skew-symmetric part $R_{\text{err}} - R_{\text{err}}^T$. The sine and cosine of the rotation angle are:

$$ \sin\theta = \tfrac{1}{2}\|v\|, \qquad \cos\theta = \frac{\operatorname{tr}(R_{\text{err}}) - 1}{2} $$

and the angle is $\theta = \operatorname{atan2}(\sin\theta, \cos\theta) \in [0, \pi]$. Using both of them, instead of the arccosine of the cosine alone, preserves accuracy for small angles.

For $\cos\theta > -0.99$ the rotation vector is

$$ e_R = \frac{\theta}{2 \sin\theta}\, v $$

with the limit $e_R = \tfrac{1}{2} v$ for $\sin\theta < 10^{-9}$ (small-angle approximation).

For $\theta$ close to $\pi$ the skew-symmetric part vanishes ($v \to 0$), so $e_R$ cannot be recovered from $v$, and the error would erroneously look like zero for a pose that is rotated by half a turn. For a rotation by $\theta$ about the unit axis $n$, the symmetric part of the matrix is 
$\tfrac{1}{2}(R_{\text{err}} + R_{\text{err}}^T) = \cos\theta\, I + (1 - \cos\theta)\, n n^T$. 
Its column $k$ with the largest diagonal element is proportional to $n_k\, n$, which gives the axis direction up to a sign:

$$ w_i = \tfrac{1}{2}\left( R_{ik} + R_{ki} \right) - \cos\theta\ \delta_{ik}, \qquad e_R = \pm\, \theta\, \frac{w}{\|w\|} $$

The sign is chosen such that $w \cdot v \geq 0$ (the sign of $v = 2 \sin\theta\, n$ is correct, even if it is small).

The combined pose error is $e = [e_p^T, e_R^T]^T \in \mathbb{R}^6$. *Note: This is not the full $SE(3)$ logarithm: the position and the rotation are treated independently, which is exactly the six-dimensional quantity that the base-frame geometric Jacobian maps joint velocities to. This vector combines meters and radians; its Euclidean norm implies an implicit weighting between positional and orientational accuracy.*

### Geometric Jacobian and DLS Update
The geometric Jacobian $J(q) \in \mathbb{R}^{6 \times 6}$ relates joint velocities to end-effector spatial velocity. For revolute joints, the $i$-th column is:

$$ J_i = \begin{bmatrix} z_{i-1} \times (p_{\text{end}} - p_{i-1}) \\ z_{i-1} \end{bmatrix} $$

where $z_{i-1}$ and $p_{i-1}$ are the joint axis and position expressed in the base frame.

To improve numerical stability near singular configurations, DLS solves the regularized optimization problem $\min_{\Delta q} \|J \Delta q - e\|^2 + \lambda^2 \|\Delta q\|^2$, yielding:

$$ \Delta q = J^T (J J^T + \lambda^2 I)^{-1} e $$

Instead of explicit inversion, the system $A x = e$ is solved via Cholesky decomposition ($A = L L^T$, where $A = J J^T + \lambda^2 I$), followed by $\Delta q = J^T x$.

### Joint Limits and Termination
After the update $\tilde{q}_i = q_{k,i} + \Delta q_i$, a joint angle that left its range is first replaced by an equivalent angle that differs by a full turn, if such an angle lies within the limits:

$$ \hat{q}_i = \begin{cases} \tilde{q}_i - 2\pi & \text{if } \tilde{q}_i > q_{\max,i} \text{ and } \tilde{q}_i - 2\pi \geq q_{\min,i} \\ \tilde{q}_i + 2\pi & \text{if } \tilde{q}_i < q_{\min,i} \text{ and } \tilde{q}_i + 2\pi \leq q_{\max,i} \\ \tilde{q}_i & \text{otherwise} \end{cases} $$

and the result is projected onto the valid joint space:

$$ q_{k+1,i} = \operatorname{clamp}(\hat{q}_i, q_{\min,i}, q_{\max,i}) $$

The iteration stops when $\|e\| < \varepsilon$. The error is evaluated before every update, including after the last permitted one, so at most `max_iterations` updates are performed. If the criterion is not met, the solver reports that it did not converge.

*Note: Wrapping and clamping ensure that intermediate steps remain within bounds but do not guarantee global convergence to the target pose if the path is obstructed by joint limits or the solver is attracted by a local minimum.*

<!--    
    ================================================================================================
-->

## 4. Trajectory Interpolation

Once $q_{\text{target}}$ is determined, the algorithm constructs a smooth joint-space path. The path is parameterized by a scalar quintic polynomial, ensuring zero joint velocity and acceleration at both endpoints (rest-to-rest motion).

### Quintic Time Scaling
A normalized time variable is defined as $\tau = t / T \in [0, 1]$. The scalar interpolation function and its derivatives are:

$$ s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5 $$

$$ s'(\tau) = 30\tau^2 - 60\tau^3 + 30\tau^4 = 30\,\tau^2 (1 - \tau)^2 $$

$$ s''(\tau) = 60\tau - 180\tau^2 + 120\tau^3 = 60\,\tau (1 - \tau)(1 - 2\tau) $$

This polynomial satisfies $s(0)=0, s(1)=1$ and $s'(0)=s'(1)=s''(0)=s''(1)=0$. 

### Joint-Space Path and Analytical Bounds
Let $\Delta q = q_{\text{target}} - q_{\text{init}}$. By the chain rule, the physical kinematic profiles are:

$$ q(t) = q_{\text{init}} + \Delta q \cdot s(\tau) $$

$$ \dot{q}(t) = \frac{\Delta q}{T} s'(\tau) $$

$$ \ddot{q}(t) = \frac{\Delta q}{T^2} s''(\tau) $$

The extrema of the normalized derivatives are known in closed form. The first derivative is non-negative and peaks at $\tau = \tfrac{1}{2}$. The second derivative has its extrema where $s'''(\tau) = 60 - 360\tau + 360\tau^2 = 0$, i.e. at $\tau = (3 \pm \sqrt{3})/6$, with equal magnitudes and opposite signs, because $s''(\tau) = -s''(1 - \tau)$:

$$ \max_{\tau \in [0,1]} s'(\tau) = \frac{15}{8}, \quad \max_{\tau \in [0,1]} s''(\tau) = -\min_{\tau \in [0,1]} s''(\tau) = \frac{10\sqrt{3}}{3} $$

Consequently, the maximum absolute velocity and acceleration for any joint $i$ can be bounded analytically:

$$ \max |\dot{q}_i| = \frac{15}{8} \frac{|\Delta q_i|}{T}, \quad \max |\ddot{q}_i| = \frac{10\sqrt{3}}{3} \frac{|\Delta q_i|}{T^2} $$

Since $s' \geq 0$, the velocity of joint $i$ has the sign of $\Delta q_i$ throughout the motion, and only the limit in that direction applies. The acceleration takes both signs with the same magnitude (acceleration first, braking afterwards), so both acceleration limits apply.

Because $s$ is monotonic on $[0, 1]$, every joint stays between $q_{\text{init},i}$ and $q_{\text{target},i}$. If both lie within the position limits, the position limits hold over the entire path.

*Note: While the polynomial is $C^2$ continuous within the segment, the jerk $s'''(\tau) = 60 - 360\tau + 360\tau^2$ equals $60$ at both boundaries ($\tau = 0$ and $\tau = 1$), meaning concatenation with stationary periods introduces a jerk discontinuity.*

<!--    
    ================================================================================================
-->

## 5. Inverse Dynamics (Recursive Newton-Euler Algorithm)

Inverse dynamics evaluates the joint torques required to produce a specified $(q, \dot{q}, \ddot{q})$. The Recursive Newton-Euler Algorithm (RNEA) computes this in $O(n)$ time via a forward kinematic recursion and a backward force/moment recursion.

The manipulator dynamics follow the standard rigid-body equation:

$$ \tau = M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) $$

RNEA evaluates this directly without explicitly constructing $M(q)$ or $C(q, \dot{q})$.

*Critical Convention: In the following equations, all vectors participating in a cross product or matrix multiplication must be expressed in the same coordinate frame. We denote quantities expressed in frame $i$ with a leading superscript ${}^i(\cdot)$. The rotation ${}^iR_{i-1} = \left({}^{i-1}R_i\right)^T$ transforms coordinates from frame $i-1$ to frame $i$, where ${}^{i-1}R_i$ is the rotation block of ${}^{i-1}T_i$ from the forward kinematics. The standard Denavit–Hartenberg convention is used: joint $i$ rotates about $z_{i-1}$, i.e. about $z_0 = [0, 0, 1]^T$ in frame $i-1$, so the joint motion is added in frame $i-1$, before the transformation to frame $i$.*

The vector from the origin of frame $i-1$ to the origin of frame $i$, expressed in frame $i$, is constant:

$$ {}^ip_i = \begin{bmatrix} a_i \\ d_i \sin\alpha_i \\ d_i \cos\alpha_i \end{bmatrix} $$

### Forward Recursion (Base to End-Effector)
Initialize base acceleration to account for gravity: ${}^0\dot{v}_0 = -g$, ${}^0\omega_0 = 0$, ${}^0\dot{\omega}_0 = 0$.

For $i = 1 \dots 6$:
1. Angular velocity: ${}^i\omega_i = {}^iR_{i-1} \left( {}^{i-1}\omega_{i-1} + z_0 \dot{q}_i \right)$
2. Angular acceleration: ${}^i\dot{\omega}_i = {}^iR_{i-1} \left( {}^{i-1}\dot{\omega}_{i-1} + z_0 \ddot{q}_i + {}^{i-1}\omega_{i-1} \times (z_0 \dot{q}_i) \right)$
3. Link origin acceleration: ${}^i\dot{v}_i = {}^iR_{i-1} {}^{i-1}\dot{v}_{i-1} + {}^i\dot{\omega}_i \times {}^ip_i + {}^i\omega_i \times ({}^i\omega_i \times {}^ip_i)$
4. Center-of-mass acceleration: ${}^i\dot{v}_{c,i} = {}^i\dot{v}_i + {}^i\dot{\omega}_i \times {}^ip_{c,i} + {}^i\omega_i \times ({}^i\omega_i \times {}^ip_{c,i})$

The origin of frame $i$ is fixed in link $i$, therefore step 3 uses the angular velocity and acceleration of link $i$, which already include the motion of joint $i$.

### Backward Recursion (End-Effector to Base)
Initialize end-effector external force/moment: ${}^7f_7 = 0$, ${}^7n_7 = 0$, ${}^7R_6 = I$.

The force ${}^if_i$ and the moment ${}^in_i$ are those exerted on link $i$ by the preceding link, expressed in frame $i$. The moment is taken about the origin of frame $i-1$, which lies on the axis of joint $i$.

For $i = 6 \dots 1$:
1. Inertial force: ${}^iF_i = m_i {}^i\dot{v}_{c,i}$
2. Inertial moment about CoM: ${}^iN_{c,i} = I_i {}^i\dot{\omega}_i + {}^i\omega_i \times (I_i {}^i\omega_i)$
3. Total force transmitted: ${}^if_i = {}^{i+1}R_i^T {}^{i+1}f_{i+1} + {}^iF_i$
4. Total moment transmitted: ${}^in_i = {}^{i+1}R_i^T {}^{i+1}n_{i+1} + {}^ip_i \times \left( {}^{i+1}R_i^T {}^{i+1}f_{i+1} \right) + \left( {}^ip_i + {}^ip_{c,i} \right) \times {}^iF_i + {}^iN_{c,i}$
5. Joint torque extraction: $\tau_i = {}^in_i \cdot \left( {}^iR_{i-1} z_0 \right) = {}^in_i \cdot \begin{bmatrix} 0 \\ \sin\alpha_i \\ \cos\alpha_i \end{bmatrix}$

The moment of the following links is transferred from the origin of frame $i$ to the origin of frame $i-1$, so the force ${}^{i+1}R_i^T\,{}^{i+1}f_{i+1}$ acts with the lever arm ${}^ip_i$, and the inertial force ${}^iF_i$ acts with the lever arm ${}^ip_i + {}^ip_{c,i}$.

<!--    
    ================================================================================================
-->

## 6. Trajectory Feasibility Evaluation

The algorithm checks whether the generated trajectory satisfies the specified joint constraints.

### Constraint Representation
For each joint $i$, the permitted signed intervals are strictly enforced:

$$ q_{\min,i} \leq q_{i} \leq q_{\max,i} $$

$$ \dot{q}_{\min,i} \leq \dot{q}_{i} \leq \dot{q}_{\max,i} $$

$$ \ddot{q}_{\min,i} \leq \ddot{q}_{i} \leq \ddot{q}_{\max,i} $$

$$ \tau_{\min,i} \leq \tau_{i,k} \leq \tau_{\max,i} $$

The torques are evaluated at the discrete time nodes $k$. The velocities and accelerations are bounded analytically over the whole trajectory (Section 4).

### Violation Metric
Position constraints are not evaluated numerically; they are independent of time scaling. If $q_{\text{init}}$ and $q_{\text{target}}$ are within bounds, the monotonic quintic interpolation guarantees the entire path remains within bounds. The inverse kinematics solver keeps $q_{\text{target}}$ within bounds, and the initial configuration is validated at the input.

For velocity, acceleration, and torque, a normalized violation ratio is computed with the limit of the sign of the value. For a generic quantity $x$ with bounds $[x_{\min}, x_{\max}]$:

$$ r = \begin{cases} x / x_{\max} & \text{if } x \geq 0 \\ x / x_{\min} & \text{if } x < 0 \end{cases} $$

Since $x_{\min} \leq 0 \leq x_{\max}$, both cases give $r \geq 0$. A symmetric treatment with $\max(|x_{\min}|, |x_{\max}|)$ would be incorrect for asymmetric limits: for the interval $[-1, 5]$ it would accept the value $-5$.

The maximum violation across all nodes, joints, and dynamic categories, never taken lower than $1$, is denoted as $\rho$. A value of $\rho = 1$ indicates that no violation was found at the sampled nodes.

### Static Infeasibility
At the first and the last node $\dot{q} = \ddot{q} = 0$, so the torques are purely gravitational and independent of the duration: $\tau(0) = g(q_{\text{init}})$ and $\tau(T) = g(q_{\text{target}})$. If either of them violates a torque limit, no duration can make the trajectory feasible, and the request is rejected at once as infeasible at any duration.

*Note: Discrete evaluation does not formally guarantee continuous-time feasibility of the torques between nodes. Dynamic feasibility relies on sufficiently dense sampling ($N$).*

<!--    
    ================================================================================================
-->

## 7. Kinodynamic Time Scaling

The final stage adjusts the trajectory duration to obtain a dynamically feasible motion. The geometric joint-space path remains unchanged; only its time parameterization is modified. The procedure has two parts: a closed-form lower bound for velocity and acceleration, and an iterative correction for the torques.

### Closed-Form Lower Bound
For every joint with $\Delta q_i \neq 0$, the analytical bounds of Section 4 give the minimal admissible durations:

$$ T_{v,i} = \frac{15}{8} \frac{|\Delta q_i|}{v_{\lim,i}}, \qquad v_{\lim,i} = \begin{cases} \dot{q}_{\max,i} & \text{if } \Delta q_i > 0 \\ -\dot{q}_{\min,i} & \text{if } \Delta q_i < 0 \end{cases} $$

$$ T_{a,i} = \sqrt{\frac{10\sqrt{3}}{3} \frac{|\Delta q_i|}{a_{\lim,i}}}, \qquad a_{\lim,i} = \min\left( \ddot{q}_{\max,i},\ -\ddot{q}_{\min,i} \right) $$

The initial duration is

$$ T_0 = \max\left( T_{\min},\ \max_i T_{v,i},\ \max_i T_{a,i} \right) $$

If a required limit ($v_{\lim,i}$ or $a_{\lim,i}$) is not positive for a joint that has to move, no finite duration exists, and the request is infeasible at any duration. With $T \geq T_0$ the velocity and acceleration limits hold over the whole trajectory, and $T_0$ is the shortest duration for which this is true.

### Time Scaling Physics
Let the original duration be $T$, and the new duration be $T_{\text{new}} = c T$ (where $c > 1$ slows the motion). The kinematic quantities scale as:

$$ \dot{q}_{\text{new}}(t) = \frac{1}{c} \dot{q}\left(\frac{t}{c}\right), \quad \ddot{q}_{\text{new}}(t) = \frac{1}{c^2} \ddot{q}\left(\frac{t}{c}\right) $$

Crucially, the joint torque does **not** scale uniformly. Substituting into the dynamics equation:

$$ \tau_{\text{new}}(t) = \frac{1}{c^2} \left[ M(q)\ddot{q} + C(q, \dot{q})\dot{q} \right] + g(q) $$

The inertial and Coriolis/centrifugal components scale by $1/c^2$, but the **gravitational component $g(q)$ remains invariant**. For one joint, $\tau = g + d / c^2$, where $d$ is the dynamic part at the original duration.

### Iterative Scaling Heuristic
Only torque limits can still be violated after the closed-form bound. The algorithm uses the following update rule when $\rho > 1.0$:

$$ T_{\text{new}} = T \cdot \sqrt{\rho} \cdot \gamma $$

**Mathematical Interpretation and Limitations:**
1. The heuristic is derived from the $1/c^2$ scaling of the dynamic part of the torque. With $c = \sqrt{\rho}$ the torque becomes $g + d/\rho$. If gravity is negligible, this brings the torque exactly to the limit.
2. With gravity, only the dynamic part shrinks. If $g$ and $d$ have the same sign, the torque exceeds the limit by $g(1 - 1/\rho)$ after one step, so the update is repeated. The excess shrinks with every iteration, and the process converges when the limit lies above the static torque along the whole path. The safety margin $\gamma \geq 1$ shortens the process by overshooting slightly. A margin below $1$ would shrink the duration and is not admissible.
3. **Static Infeasibility:** If a configuration is statically infeasible (i.e., the gravity torque $g(q)$ alone exceeds $\tau_{\max}$), no amount of time scaling ($c \rightarrow \infty$) will resolve the violation. At the first and the last node this case is detected immediately (Section 6). If the static torque exceeds its limit only inside the path, the algorithm will eventually hit `max_scaling_iterations` and fail, which is the mathematically correct behavior for an unreachable dynamic state.

<!--    
    ================================================================================================
-->

## 8. Final Trajectory Representation

Upon successful convergence, the pipeline outputs a time-parameterized trajectory tuple:

$$ \mathcal{T} = \left( \mathbf{t}, \mathbf{Q}, \dot{\mathbf{Q}}, \ddot{\mathbf{Q}}, \boldsymbol{\Tau} \right) $$

- $\mathbf{t} \in \mathbb{R}^{N+1}$: Strictly increasing time grid with $t_0 = 0$ and $t_N = T_{\text{final}}$.
- $\mathbf{Q}, \dot{\mathbf{Q}}, \ddot{\mathbf{Q}}, \boldsymbol{\Tau} \in \mathbb{R}^{(N+1) \times 6}$: Matrices where row $k$ contains the joint states at time $t_k$.

All output arrays are guaranteed to be finite and C-contiguous in memory. The velocity and acceleration limits hold over the whole trajectory, the position limits hold by construction, and the torque limits are satisfied at the discrete time nodes.

<!--    
    ================================================================================================
-->
