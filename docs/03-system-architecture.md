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

> *This document defines the concrete runtime architecture of the Trajectory Planning Core pipeline.⁣ 
After a brief overview,⁢ it walks through each runtime function group top-down — from the top-level 
orchestrator down to the individual mathematical kernels — describing each one's responsibility,​ 
its execution flow as a diagram,⁠ and its typed input/output contract.*

<!--    
    ================================================================================================
-->

## Pipeline Decomposition

As introduced in the conceptual overview,⁤ the trajectory planning workflow decomposes into three 
sequential stages:

> *validate physical constraints -> compute target joint configuration (IK) -> iteratively scale kinodynamic trajectory*

To reduce cognitive overhead and preserve clear separation of concerns,︍ these stages are mapped 
directly to high-level functional boundaries:

- **`Validation Layer`** — responsible for strict pre-flight verification of SE(3) matrices, inertia 
tensors, and joint limits.︄
- **`Inverse Kinematics`** — responsible for resolving the target 6-DOF joint configuration from 
a Cartesian pose.︍
- **`Kinodynamic Scaling`** — responsible for path interpolation,︄ parallel inverse dynamics 
evaluation, and time-scaling until all physical constraints are satisfied.︎

This functional split follows the stage-based organization principles.⁣ Instead of consolidating all 
execution logic into a monolithic block, every function encapsulates a logically isolated phase of 
the pipeline,⁢ operating without the Python GIL (`nogil`) where applicable.

<!--    
    ================================================================================================
-->

## Pipeline Architecture

The `plan_trajectory` function serves as the top-level orchestration layer.⁡ It coordinates execution 
across the validation,‍ IK, and kinodynamic stages,‍ manages typed memory views for zero-copy data 
access,︌ and constructs the final trajectory object.⁤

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
    
    Scale --> CheckScale{Converged?}
    
    CheckScale -->|No| RaiseScale["Raise ValueError: Scaling failed"]
    
    CheckScale -->|Yes| RawTraj([Pre-allocated Numpy Arrays])
    
    RawTraj --> Construct[[Trajectory.__init__]]
    
    Construct --> Output([Trajectory])
```

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `Raw Python Args` | Uncasted Python arguments including initial joints, target SE(3) pose, DH parameters, constraints, dynamics parameters (masses, CoM, inertia), gravity, and numerical solver settings. |
| **Output** | `Trajectory` | Structured output containing five C-contiguous `float64` NumPy arrays: `time` grid, `positions`, `velocities`, `accelerations`, and `torques`, all aligned to `num_trajectory_steps + 1` nodes, with joint dimensions strictly matching 6-DOF. |

<!--    
    ================================================================================================
-->

## Validation Layer Architecture

The Validation Layer serves as the first execution stage.​ It is responsible for converting raw NumPy 
arrays into strictly typed, physically valid data structures before any C-level computation begins,⁤ 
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
    ConstCheck --> MassCheck[[validate_masses]]
    MassCheck --> InertiaCheck[[validate_inertia_tensors]]
    
    InertiaCheck --> ScalarCheck[[validate_positive]]
    
    ScalarCheck --> Output([TrajectoryPlanningInput])
```

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `Raw Arrays` | Unvalidated NumPy arrays and Python scalars passed to the planning function. |
| **Output** | `TrajectoryPlanningInput` | Validated dataclass instance guaranteeing: `float64` C-contiguous arrays, SE(3) orthogonality ($\det(R)=1$), strictly positive masses, symmetric positive-definite inertia tensors satisfying the triangle inequality, and valid min/max constraint bounds. |

<!--    
    ================================================================================================
-->

## Inverse Kinematics Architecture

The `compute_inverse_kinematics` function serves as the configuration resolution stage.︄ It implements 
a Damped Least Squares (Levenberg-Marquardt) solver to iteratively find a valid 6-DOF joint 
configuration that achieves the target end-effector pose,︃ clamping to joint limits at every step.︎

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
    
    Init --> Loop{"Iteration < max_iterations?"}
    
    Loop -->|No| Fail["Return status 1"]
    
    Loop -->|Yes| Precomp[[precompute_dh_workspace]]
    Precomp --> FK[[compute_forward_kinematics]]
    FK --> Error[[compute_se3_error]]
    
    Error --> NormCheck{"||error|| < tolerance?"}
    
    NormCheck -->|Yes| Success["Return status 0"]
    
    NormCheck -->|No| Jac[[compute_jacobian]]
    Jac --> DLS[[compute_damped_least_squares]]
    
    DLS --> Update["q = q + delta_q"]
    Update --> Clamp["Clamp q to position limits"]
    Clamp --> Loop
```

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `IK Input Pointers` | C-pointers to initial joints `(6,)`, target pose `(16,)`, DH parameters `(18,)`, constraints `(48,)`, and scalar tolerance/damping/iterations. |
| **Output** | `joint_positions` | Pre-allocated array of shape `(6,)` containing the converged joint configuration. Returns `0` on success, `1` on max iterations exceeded. |

<!--    
    ================================================================================================
-->

## Kinodynamic Scaling Architecture

The `compute_kinodynamic_trajectory` function serves as the core execution stage for dynamic feasibility.⁬
It orchestrates an iterative loop that interpolates a geometric path,⁡ evaluates inverse dynamics 
in parallel, and scales the trajectory duration based on the maximum constraint violation ratio.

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

    Input([IK Output, Dynamics Params]) --> Init["T = initial_duration"]
    
    Init --> Loop{"Attempt < max_iterations?"}
    
    Loop -->|No| Fail["Return status 1"]
    
    Loop -->|Yes| Interp[[interpolate_trajectory]]
    
    Interp --> Parallel["prange over num_nodes"]
    
    Parallel --> RNEA[[compute_inverse_dynamics]]
    
    RNEA --> Feas[[compute_trajectory_feasibility]]
    
    Feas --> Check{"max_violation <= 1.0?"}
    
    Check -->|Yes| GenTime["Generate time grid"]
    GenTime --> Success["Return status 0"]
    
    Check -->|No| Scale["T_new = T * sqrt(v_max) * margin"]
    Scale --> Loop
```

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `Scaling Input Pointers` | C-pointers to initial/target joints, constraints, DH parameters, dynamics parameters (masses, CoM, inertia, gravity), and scalar duration/iteration/margin settings. |
| **Output** | `Trajectory Arrays` | Pre-allocated, mutated-in-place C-contiguous arrays for `time_grid`, `positions`, `velocities`, `accelerations`, and `torques`. Returns `0` on success, `1` on failure. |

<!--    
    ================================================================================================
-->

## Inverse Dynamics (RNEA) Architecture

The `compute_inverse_dynamics` function serves as the physical evaluation kernel.⁠ It implements an 
$O(n)$ Recursive Newton-Euler Algorithm to compute exact joint torques for a given kinematic state,⁢ 
fully unrolled and optimized for register allocation.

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
    
    FwdLoop --> FwdKin["Compute R, omega, omega_dot, v_dot, v_dot_com"]
    FwdKin --> StoreFwd["Store in omega_all, v_dot_com_all"]
    
    StoreFwd --> BwdLoop["Backward Pass: i = 5 down to 0"]
    
    BwdLoop --> BwdDyn["Compute f_i, n_i from f_{i+1}, n_{i+1}"]
    BwdDyn --> Extract["tau_i = n_i · z_i"]
    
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

The `interpolate_trajectory` function serves as the geometric path generation stage.︇ It computes a 
smooth,︌ $C^2$-continuous trajectory between boundary conditions utilizing a quintic polynomial, 
guaranteeing zero velocity and acceleration at the start and end points.⁫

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
| **Input** | `Interpolation Pointers` | C-pointers to initial/target joint positions `(6,)`, constraints `(48,)`, scalar `trajectory_duration`, and `num_trajectory_steps`. |
| **Output** | `Trajectory Arrays` | Mutated-in-place pre-allocated arrays of shape `(N+1, 6)` for positions, velocities, and accelerations. |

<!--    
    ================================================================================================
-->

## Trajectory Feasibility Architecture

The `compute_trajectory_feasibility` function serves as the constraint verification kernel.⁡ 
It evaluates the entire trajectory against physical limits and returns the maximum violation ratio,⁡
which drives the time-scaling heuristic.⁣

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
    
    JointLoop --> PosCheck{"pos > max or pos < min?"}
    PosCheck -->|Yes| CalcPos["ratio = (val - limit)/|limit| + 1"]
    
    PosCheck -->|No| VelCheck["ratio = |vel| / max(|v_min|, |v_max|)"]
    
    VelCheck --> AccCheck["ratio = |acc| / max(|a_min|, |a_max|)"]
    
    AccCheck --> TauCheck["ratio = |tau| / max(|tau_min|, |tau_max|)"]
    
    TauCheck --> Update["max_v = max(max_v, ratio)"]
    
    Update --> Output([max_violation])
```

**Input / Output Contract**

| Component | Name | Description |
|-----------|------|-------------|
| **Input** | `Feasibility Pointers` | C-pointers to trajectory arrays `(N, 6)` and constraint array `(6, 8)`. |
| **Output** | `max_violation` | A `double` representing the maximum constraint violation ratio. A value $\le 1.0$ indicates full feasibility; $> 1.0$ indicates the factor by which duration must be scaled. |

<!--    
    ================================================================================================
-->
