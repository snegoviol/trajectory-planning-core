<!--    
    ================================================================================================
    
    Copyright (c) 2026 Ilya Snegov
    
    Dedicated to the public domain under the Creative Commons
    CC0 1.0 Universal Public Domain Dedication (the "Dedication").
    You may obtain a copy of the Dedication at
    
    https://creativecommons.org/publicdomain/zero/1.0/legalcode.en

    ================================================================================================
    docs/01-concept.md
    ================================================================================================
-->

# I. Conceptual Overview

> *This document describes the high-level conceptual architecture and foundational design 
decisions of the Trajectory Planning Core project.*

<!--    
    ================================================================================================
-->

## Task

When I started this project, I set a concrete goal for myself: build a high-performance, from-scratch 
trajectory planning library for a 6-DOF anthropomorphic robotic arm (serial manipulator). Before writing 
the first line of code, I needed to formalize exactly what the system must do — and, just as importantly, 
the properties it must satisfy. I captured this as two sets of requirements: functional requirements, 
describing *what* the system produces, and non-functional requirements, describing *how* it must behave.

**Functional Requirements**

| ID | Requirement |
|---|---|
| **FR‑1** | The system accepts a complete robot description, physical constraints, an initial configuration (which must lie within the position limits), and a target state, and computes a smooth, dynamically feasible trajectory between them. |
| **FR‑2** | The generated trajectory must strictly satisfy all provided physical constraints. Velocity and acceleration limits hold over the whole trajectory, because the extrema of the interpolation profile are known in closed form. Torque limits hold at every evaluated discrete time node. Position limits hold by construction, since the motion is monotonic between two configurations that both lie within them. |
| **FR‑3** | The output must be a structured, discretized representation of the trajectory over a strictly increasing time grid. |
| **FR‑4** | The system must be invocable from Python. |
| **FR‑5** | The trajectory must be computed assuming **zero boundary conditions for both velocity and acceleration** at the start and end of the motion (i.e., $\dot{q}(0) = \dot{q}(T) = 0$ and $\ddot{q}(0) = \ddot{q}(T) = 0$). This defines a point-to-point rest-to-rest motion profile. **However, the joint torques at the boundaries are NOT required to be zero**; they must satisfy $\tau(0) = g(q_{init})$ and $\tau(T) = g(q_{target})$, where $g(q)$ represents the gravity compensation torque. This ensures that the commanded joint torques provide the gravity compensation required to maintain the specified configurations at rest, as dictated by the inverse dynamics equation $\tau = M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q)$. |

**Non-Functional Requirements**

| ID | Requirement |
|---|---|
| **NFR‑1** | Performance-critical numerical kernels must execute at speeds comparable to native C implementations, minimizing computational overhead even for complex trajectories. |
| **NFR‑2** | Core mathematical operations (kinematics, Jacobian computation, numerical solvers, and inverse dynamics) must be implemented from scratch without relying on external robotics libraries or high-level solvers. |
| **NFR‑3** | The project must be easily buildable and installable by users on their machines, with all build-time dependencies (like C-compilers) managed automatically. |
| **NFR‑4** | The primary goal is to serve as a clear, demonstrative reference implementation of trajectory planning algorithms, prioritizing code clarity and fundamental correctness over exhaustive production-grade edge-case handling. |

<!--    
    ================================================================================================
-->

## First Decisions

Based on the requirements above, I made the following foundational design decisions. Each one is 
traced back to the requirement that motivates it.

| Decision | Rationale |
|----------|-----------|
| **Python API with Cython Core** | Satisfying **FR‑4** requires the system to be callable from Python, while satisfying **NFR‑1** requires high execution speed. Cython bridges this gap by translating performance-critical code into C, which is then compiled into native machine code. With statically typed variables, it allows numerical kernels to achieve performance comparable to hand-written C implementations while automatically handling Python extension boilerplate. This provides seamless integration, while still granting full control to release the Python Global Interpreter Lock (`nogil`) and enable parallel execution via OpenMP. |
| **Single High-Level Python Entry Point** | To minimize the overhead of crossing the Python/C boundary, the system exposes a single `plan_trajectory` function. This ensures that Python objects (NumPy arrays) are validated and converted to C memory views exactly once, the numerical stages of the pipeline execute without the Python Global Interpreter Lock (`nogil`), and the final result is assembled into a Python object only at the very end. By utilizing compatible NumPy arrays and typed memory views, this architecture enables zero-copy data exchange during the core computation, operating directly on the original array buffers. |
| **Parallel Execution for Inverse Dynamics** | As a direct consequence of the **NFR‑1** (High Performance) requirement, the inverse dynamics evaluation across the trajectory nodes is parallelized using OpenMP (`prange`). Inverse dynamics evaluations at individual trajectory nodes are independent of one another, so this parallelization uses the available hardware without altering the algorithmic complexity. The benefit grows with the number of trajectory nodes: for short trajectories the loop is small, and the fixed cost of a request dominates the total time (see the performance benchmarks). |
| **From-Scratch Mathematical Implementation** | To satisfy **NFR‑2** and the educational nature of the project (**NFR‑4**), external libraries like Pinocchio or SciPy were deliberately avoided. Implementing forward kinematics, Jacobian computation, numerical inverse kinematics solvers, and inverse dynamics algorithms from scratch demonstrates a fundamental understanding of robot dynamics and ensures the mathematical core remains self-contained. |
| **Pixi as Build and Environment Manager** | Satisfying **NFR‑3** requires a robust build system. Pixi is chosen because it provides fully reproducible project environments through explicit dependency declarations and lockfiles (e.g., declaring the C-compiler as a dependency ensures it installs correctly anywhere). This allows users to easily build the package for their machine with a single command. |
| **Strict Platform Constraints** | Out-of-the-box support is explicitly limited to `GNU/Linux`-based systems (and `x86_64` architecture for development). Given the project's scope and focus on foundational correctness, maintaining cross-platform compatibility is outside the current objectives. Restricting the baseline environment ensures the code compiles and runs reliably without disproportionate engineering overhead. |
| **Separate Licensing Strategy** | The source code is licensed under the Apache License, Version 2.0, while all documentation and auxiliary files are dedicated to the public domain under Creative Commons CC0 1.0. Because the project implements well-known, non-proprietary algorithms for educational purposes, this maximizes the freedom for others to learn from, modify, and use the material without legal friction. |

<!--    
    ================================================================================================
-->

## Pipeline Blueprint

With the task constraints and foundational decisions established, I needed to translate them into 
a concrete execution graph. I organised the flow as a strict sequential pipeline, 
where data passes through rigorous Python validation, followed by high-performance, Cython computations 
for inverse kinematics and kinodynamic scaling. 

```mermaid
flowchart TD
    subgraph Legend[" "]
        direction LR
        L1["Action"]
        L2(["Data"])
        L3{"Decision"}
    end

    Begin([Begin]) --> Start([User Input: Robot Model, Constraints, Target])
    Start --> Validate[Python Boundary: Strict Input Validation]
    Validate --> CheckValid{Is input valid?}
    
    CheckValid -->|No| RaiseError[Raise ValueError / TypeError]
    CheckValid -->|Yes| IK["Cython: Numerical Inverse Kinematics Solver"]
    
    IK --> CheckIK{IK Converged?}
    CheckIK -->|No| RaiseIKError[Raise ValueError: IK Failed]
    CheckIK -->|Yes| Bound["Cython: Minimal Duration from Velocity and Acceleration Limits (closed form)"]
    
    Bound --> CheckLimits{"Motion possible? (no zero limit in a required direction)"}
    CheckLimits -->|No| RaiseInfeasibleError[Raise ValueError: Infeasible at Any Duration]
    CheckLimits -->|Yes| ScaleLoop{Kinodynamic Scaling Loop}
    
    ScaleLoop --> Interp["Cython: Smooth Kinematic Interpolation"]
    Interp --> RNEA["Cython (nogil, OpenMP prange): Parallel Inverse Dynamics Evaluation"]
    RNEA --> Feasibility["Cython: Compute Max Constraint Violation Ratio"]
    
    Feasibility --> CheckStatic{"Endpoint gravity torque exceeds a limit?"}
    CheckStatic -->|Yes| RaiseInfeasibleError
    CheckStatic -->|No| CheckFeasible{Max Violation <= 1.0?}
    
    CheckFeasible -->|No| Rescale["Rescale Duration: T_new = T_old * sqrt(violation) * safety_margin"]
    Rescale --> CheckMaxIter{Max iterations reached?}
    CheckMaxIter -->|No| ScaleLoop
    CheckMaxIter -->|Yes| RaiseScaleError[Raise ValueError: Scaling Failed]
    
    CheckFeasible -->|Yes| Assemble[Python: Assemble Trajectory Dataclass]
    Assemble --> CheckOutputValid{Is output valid?}
    
    CheckOutputValid -->|No| RaiseOutputError[Raise ValueError: Output Validation Failed]
    CheckOutputValid -->|Yes| Output([Output: Time Grid, Positions, Velocities, Accelerations, Torques])
    
    Output --> End([End])
    RaiseError --> End
    RaiseIKError --> End
    RaiseInfeasibleError --> End
    RaiseScaleError --> End
    RaiseOutputError --> End
```

> **Note on Final Output Validation:**  
> While a validation failure at the final output stage should theoretically never occur if all internal computations behave as expected according to their discrete formulations, this check is intentionally retained as a matter of defensive programming and good engineering hygiene: never implicitly trust data crossing the C/Python boundary, even if it was just generated internally.  
>   
> One might argue that this additional validation introduces overhead that conflicts with **NFR‑1** (High Performance). However, this is not a genuine contradiction. The requirement to expose the system as a Python-callable library (see **FR‑4**) already implies that absolute maximum performance is not the goal — Python itself introduces overhead compared to a pure C implementation. The objective is to achieve *near-C speeds within the Python ecosystem*, and this final validation fits naturally within that philosophy: it adds a small, bounded cost while significantly improving robustness and maintainability.

<!--    
    ================================================================================================
-->
