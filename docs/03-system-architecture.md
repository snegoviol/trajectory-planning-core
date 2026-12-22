<!--    
    ================================================================================================
    
    Copyright (c) 2026 Ilya Snegov
    
    Dedicated to the public domain under the Creative Commons
    CC0 1.0 Universal Public Domain Dedication (the "Dedication").
    You may obtain a copy of the Dedication at
    
    https://creativecommons.org/publicdomain/zero/1.0/legalcode.en

    ================================================================================================
    docs/03-system-architecture.md
    ================================================================================================
-->

# III. System Architecture

> *This document defines the concrete runtime architecture of the Trajectory Planning Core pipeline. 
After a brief overview, it walks through each runtime function group top-down — from the top-level 
orchestrator down to the individual mathematical kernels — describing each one's responsibility, 
its execution flow as a diagram, and its typed input/output contract.*

<!--    
    ================================================================================================
-->

## Pipeline Decomposition

As introduced in the conceptual overview, the trajectory planning workflow decomposes into three 
sequential stages:

> *validate physical constraints -> compute target joint configuration (IK) -> iteratively scale kinodynamic trajectory*

To reduce cognitive overhead and preserve clear separation of concerns, these stages are mapped 
directly to high-level functional boundaries:

- **`Validation Layer`** — responsible for strict pre-flight verification of SE(3) matrices, inertia 
tensors, joint limits, and the consistency of the initial configuration and solver settings with them.
- **`Inverse Kinematics`** — responsible for resolving the target 6-DOF joint configuration from 
a Cartesian pose.
- **`Kinodynamic Scaling`** — responsible for the closed-form duration bound from velocity and 
acceleration limits, path interpolation, parallel inverse dynamics evaluation, and time-scaling until 
all physical constraints are satisfied, or until the request is proven infeasible.

This functional split follows the stage-based organization principles. Instead of consolidating all 
execution logic into a monolithic block, every function encapsulates a logically isolated phase of 
the pipeline, operating without the Python GIL (`nogil`) where applicable.

<!--    
    ================================================================================================
-->

## Pipeline Architecture

The `plan_trajectory` function serves as the top-level orchestration layer. It coordinates execution 
across the validation, IK, and kinodynamic stages, manages typed memory views for zero-copy data 
access, and constructs the final trajectory object.

**Architecture Diagram**

```mermaid
flowchart TD
    subgraph Legend[" "]
        direction LR
        L1["Action"]
        L4[[Function]]
        L2{"Decision"}
        L3(["Data"])
    end

    Input([Raw Python Args]) --> Validate[[TrajectoryPlanningInput.__post_init__]]

    Validate --> CheckValid{Validation passed?}

    CheckValid -->|No| RaiseErr["Raise TypeError/ValueError"]
    
    CheckValid -->|Yes| ValidData([TrajectoryPlanningInput])
    
    ValidData --> IK[[compute_inverse_kinematics]]
    
    IK --> CheckIK{Converged?}
    
    CheckIK -->|No| RaiseIK["Raise ValueError: IK failed"]
    
    CheckIK -->|Yes| TargetJoints([Target Joint Positions])
    
    TargetJoints --> Scale[[compute_kinodynamic_trajectory]]
    
    Scale --> CheckScale{Status?}
    
    CheckScale -->|"1: not converged"| RaiseScale["Raise ValueError: Scaling failed"]
    CheckScale -->|"2: infeasible"| RaiseInfeasible["Raise ValueError: Infeasible at any duration"]
    
    CheckScale -->|"0: converged"| RawTraj([Pre-allocated Numpy Arrays])
    
    RawTraj --> Construct[[Trajectory.__init__]]
    
    Construct --> Output([Trajectory])
```

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `Raw Python Args` | Uncasted Python arguments including initial joints, target SE(3) pose, DH parameters, constraints, dynamics parameters (masses, CoM, inertia), gravity, and numerical solver settings. |
| **Output** | `Trajectory` | Structured output containing five C-contiguous `float64` NumPy arrays: `time` grid, `positions`, `velocities`, `accelerations`, and `torques`, all aligned to `num_trajectory_steps + 1` nodes, with joint dimensions strictly matching 6-DOF. |
| **Errors** | `TypeError` / `ValueError` | Raised for an invalid input, an inverse kinematics that did not converge, a scaling that did not converge within the allowed number of iterations, and a request that is infeasible at any duration. The messages distinguish these causes. |

<!--    
    ================================================================================================
-->

## Validation Layer Architecture

The Validation Layer serves as the first execution stage. It is responsible for converting raw NumPy 
arrays into strictly typed, physically valid data structures before any C-level computation begins, 
preventing silent failures or NaN propagation in the `nogil` core.

**Architecture Diagram**

```mermaid
flowchart TD
    subgraph Legend[" "]
        direction LR
        L1["Action"]
        L4[[Function]]
        L2{"Decision"}
        L3(["Data"])
    end

    Input([Raw Arrays]) --> TypeCheck[[validate_numpy_float64]]
    TypeCheck --> ContigCheck[[validate_contiguous]]
    ContigCheck --> FiniteCheck[[validate_finite]]
    FiniteCheck --> ShapeCheck[[validate_shape]]
    
    ShapeCheck --> SE3Check[[validate_se3]]
    SE3Check --> ConstCheck[[validate_constraints]]
    ConstCheck --> StartCheck["Check initial positions against position limits"]
    StartCheck --> MassCheck[[validate_masses]]
    MassCheck --> InertiaCheck[[validate_inertia_tensors]]
    
    InertiaCheck --> ScalarCheck[[validate_positive]]
    ScalarCheck --> MarginCheck[[validate_at_least_one]]
    
    MarginCheck --> Output([TrajectoryPlanningInput])
```

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `Raw Arrays` | Unvalidated NumPy arrays and Python scalars passed to the planning function. |
| **Output** | `TrajectoryPlanningInput` | Validated dataclass instance guaranteeing: `float64` C-contiguous arrays, SE(3) orthogonality ($\det(R)=1$), strictly positive masses, symmetric positive-definite inertia tensors satisfying the triangle inequality, valid min/max constraint bounds (velocity, acceleration, and torque bounds include `0.0`), an initial configuration inside the position limits, and a `scaling_safety_margin` of at least `1.0`. |

<!--    
    ================================================================================================
-->

## Inverse Kinematics Architecture

The `compute_inverse_kinematics` function serves as the configuration resolution stage. It implements 
a Damped Least Squares (Levenberg-Marquardt) solver to iteratively find a valid 6-DOF joint 
configuration that achieves the target end-effector pose, keeping the joints within their limits at every step: 
an angle that leaves its range is shifted by $2\pi$ when the shifted value is admissible, and clamped otherwise.

**Architecture Diagram**

```mermaid
flowchart TD
    subgraph Legend[" "]
        direction LR
        L1["Action"]
        L4[[Function]]
        L2{"Decision"}
        L3(["Data"])
    end

    Input([Initial Joints, Target SE3]) --> Init["Initialize q = q_initial"]
    
    Init --> Precomp[[precompute_dh_workspace]]
    Precomp --> FK[[compute_forward_kinematics]]
    FK --> Error[[compute_se3_error]]
    
    Error --> NormCheck{"||error|| < tolerance?"}
    
    NormCheck -->|Yes| Success["Return status 0"]
    
    NormCheck -->|No| LastCheck{"Iteration == max_iterations?"}
    
    LastCheck -->|Yes| Fail["Return status 1"]
    
    LastCheck -->|No| Jac[[compute_jacobian]]
    Jac --> DLS[[compute_damped_least_squares]]
    
    DLS --> Update["q = q + delta_q"]
    Update --> Wrap["Shift by 2*pi into limits if possible, otherwise clamp to position limits"]
    Wrap --> Precomp
```

The pose error is evaluated before every update, including after the last one, so a solution found by the 
final iteration is not lost. `compute_se3_error` combines the position difference with the rotation vector 
of the relative rotation (the logarithmic map of $SO(3)$), including the case of rotations close to $\pi$.

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `IK Input Pointers` | C-pointers to initial joints `(6,)`, target pose `(16,)`, DH parameters `(18,)`, constraints `(48,)`, and scalar tolerance/damping/iterations. |
| **Output** | `joint_positions` | Pre-allocated array of shape `(6,)` containing the converged joint configuration. Returns `0` on success, `1` when the error does not fall below the tolerance within `max_iterations` updates. |

<!--    
    ================================================================================================
-->

## Kinodynamic Scaling Architecture

The `compute_kinodynamic_trajectory` function serves as the core execution stage for dynamic feasibility.
It first raises the duration to the closed-form lower bound imposed by the velocity and acceleration 
limits. It then orchestrates an iterative loop that interpolates a geometric path, evaluates inverse dynamics 
in parallel, and scales the trajectory duration based on the maximum constraint violation ratio. 
Only the torque limits can still be violated inside the loop.

**Architecture Diagram**

```mermaid
flowchart TD
    subgraph Legend[" "]
        direction LR
        L1["Action"]
        L4[[Function]]
        L2{"Decision"}
        L3(["Data"])
    end

    Input([IK Output, Dynamics Params]) --> Bound["T = max(initial_duration, closed-form bound for velocity and acceleration)"]
    
    Bound --> ZeroCheck{"A required limit is zero?"}
    
    ZeroCheck -->|Yes| Infeasible["Return status 2"]
    
    ZeroCheck -->|No| Loop{"Attempt < max_iterations?"}
    
    Loop -->|No| Fail["Return status 1"]
    
    Loop -->|Yes| Interp[[interpolate_trajectory]]
    
    Interp --> Parallel["prange over num_nodes"]
    
    Parallel --> RNEA[[compute_inverse_dynamics]]
    
    RNEA --> Feas[[compute_trajectory_feasibility]]
    
    Feas --> Static{"Endpoint torque exceeds a limit?"}
    
    Static -->|Yes| Infeasible
    
    Static -->|No| Check{"max_violation <= 1.0?"}
    
    Check -->|Yes| GenTime["Generate time grid"]
    GenTime --> Success["Return status 0"]
    
    Check -->|No| Scale["T_new = T * sqrt(violation) * margin"]
    Scale --> Loop
```

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `Scaling Input Pointers` | C-pointers to initial/target joints, constraints, DH parameters, dynamics parameters (masses, CoM, inertia, gravity), and scalar duration (a lower bound, which the stage may only increase)/iteration/margin settings. |
| **Output** | `Trajectory Arrays` | Pre-allocated, mutated-in-place C-contiguous arrays for `time_grid`, `positions`, `velocities`, `accelerations`, and `torques`, and the final duration. Returns `0` on success, `1` when the limits are not satisfied within `max_iterations`, and `2` when the request is infeasible at any duration (a static endpoint torque exceeds its limit, or a required direction has a zero velocity or acceleration limit). The arrays are meaningful only when the status is `0`. |

<!--    
    ================================================================================================
-->

## Inverse Dynamics (RNEA) Architecture

The `compute_inverse_dynamics` function serves as the physical evaluation kernel. It implements an 
$O(n)$ Recursive Newton-Euler Algorithm to compute exact joint torques for a given kinematic state, 
for the standard Denavit-Hartenberg convention, using small inlined helpers for $3$-vector operations on 
fixed-size stack buffers.

**Architecture Diagram**

```mermaid
flowchart TD
    subgraph Legend[" "]
        direction LR
        L1["Action"]
        L4[[Function]]
        L3(["Data"])
    end

    Input([q, q_dot, q_ddot]) --> InitBase["v_dot_base = -gravity"]
    
    InitBase --> FwdLoop["Forward Pass: i = 0 to 5"]
    
    FwdLoop --> FwdKin["Compute R_i, p_i, omega, omega_dot, v_dot, F_i, N_i"]
    FwdKin --> StoreFwd["Store R_i, p_i, F_i, N_i"]
    
    StoreFwd --> BwdLoop["Backward Pass: i = 5 down to 0"]
    
    BwdLoop --> BwdDyn["f_i = R_{i+1} f_{i+1} + F_i; n_i = R_{i+1} n_{i+1} + p_i x R_{i+1} f_{i+1} + (p_i + r_i) x F_i + N_i"]
    BwdDyn --> Extract["tau_i = n_i · [0, sin(alpha_i), cos(alpha_i)]"]
    
    Extract --> Output([joint_torques])
```

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `RNEA Input Pointers` | C-pointers to joint state `(6,)`, DH parameters `(18,)`, dynamics parameters, and gravity `(3,)`. |
| **Output** | `joint_torques` | Pre-allocated array of shape `(6,)` containing the computed joint torques required to achieve the specified kinematic state. |

<!--    
    ================================================================================================
-->

## Trajectory Interpolation Architecture

The `interpolate_trajectory` function serves as the geometric path generation stage. It computes a 
smooth, $C^2$-continuous trajectory between boundary conditions utilizing a quintic polynomial, 
guaranteeing zero velocity and acceleration at the start and end points.

**Architecture Diagram**

```mermaid
flowchart TD
    subgraph Legend[" "]
        direction LR
        L1["Action"]
        L4[[Function]]
        L3(["Data"])
    end

    Input([q_init, q_target, T, N]) --> Loop["k = 0 to N"]
    
    Loop --> Tau["tau = k / N"]
    
    Tau --> Quintic["s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5"]
    Quintic --> Deriv["ds/dtau, d2s/dtau2"]
    
    Deriv --> ChainRule["Apply chain rule: / T, / T^2"]
    
    ChainRule --> JLoop["j = 0 to 5"]
    
    JLoop --> Assign["pos, vel, acc = f(q_init, q_target, s, ds, d2s)"]
    
    Assign --> Output([Mutated Trajectory Arrays])
```

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `Interpolation Pointers` | C-pointers to initial/target joint positions `(6,)`, constraints `(48,)` (reserved, currently not used by the interpolation), scalar `trajectory_duration`, and `num_trajectory_steps`. |
| **Output** | `Trajectory Arrays` | Mutated-in-place pre-allocated arrays of shape `(N+1, 6)` for positions, velocities, and accelerations. |

<!--    
    ================================================================================================
-->

## Trajectory Feasibility Architecture

The `compute_trajectory_feasibility` function serves as the constraint verification kernel. 
It evaluates the velocities, accelerations, and torques of the trajectory against their limits and 
returns the maximum violation ratio, which drives the time-scaling heuristic. Every value is compared 
with the limit of its own sign. Positions are not checked here: the interpolation is monotonic between 
two configurations that already lie within the position limits.

**Architecture Diagram**

```mermaid
flowchart TD
    subgraph Legend[" "]
        direction LR
        L1["Action"]
        L4[[Function]]
        L2{"Decision"}
        L3(["Data"])
    end

    Input([Traj Arrays, Constraints]) --> Init["max_v = 1.0"]
    
    Init --> NodeLoop["i = 0 to num_nodes"]
    
    NodeLoop --> JointLoop["j = 0 to 5"]
    
    JointLoop --> VelCheck["ratio = |vel| / (vel_max if vel >= 0 else -vel_min)"]
    
    VelCheck --> AccCheck["ratio = |acc| / (acc_max if acc >= 0 else -acc_min)"]
    
    AccCheck --> TauCheck["ratio = |tau| / (tau_max if tau >= 0 else -tau_min)"]
    
    TauCheck --> Update["max_v = max(max_v, ratio)"]
    
    Update --> Output([max_violation])
```

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `Feasibility Pointers` | C-pointers to trajectory arrays `(N, 6)` (the positions are accepted but not evaluated) and constraint array `(6, 8)`. |
| **Output** | `max_violation` | A `double` representing the maximum constraint violation ratio, never lower than `1.0`. The value `1.0` indicates full feasibility; a value $> 1.0$ is the factor by which a limit is exceeded, and drives the duration rescaling. |

<!--    
    ================================================================================================
-->
