<!--    
    ================================================================================================
    
    Copyright (c) 2026 Ilya Snegov
    
    Dedicated to the public domain under the Creative Commons
    CC0 1.0 Universal Public Domain Dedication (the "Dedication").
    You may obtain a copy of the Dedication at
    
    https://creativecommons.org/publicdomain/zero/1.0/legalcode.en

    ================================================================================================
    docs/06-project-structure.md
    ================================================================================================
-->

# VI. Detailed Project Structure

> *This document describes the logical organization of the Trajectory Planning Core project.*

<!--    
    ================================================================================================
-->

## Repository Layout

```sh
trajectory-planning-core/
├── README.md                       # General project overview.
│
├── LICENSE.txt                     # Licensing overview: states which license applies
│                                   # to which files and to the conda package.
│
├── LICENSES/                       # Full texts of all licenses used in the project.
│   │
│   ├── Apache-2.0.txt                  # Apache License, Version 2.0.
│   │
│   └── CC0-1.0.txt                     # Creative Commons CC0 1.0 Universal Public Domain
│                                       # Dedication.
│
├── recipes/trajectory-planning/    # Conda recipe for building and installing the project
│   │                               # as a dependency via `pixi build`.
│   │
│   ├── LICENSE.txt                     # Licensing notice shipped with the conda package.
│   │
│   ├── LICENSES/                       # License texts shipped with the conda package.
│   │   │
│   │   ├── Apache-2.0.txt                  # Apache License, Version 2.0.
│   │   │
│   │   └── CC0-1.0.txt                     # Creative Commons CC0 1.0 Universal Public
│   │                                       # Domain Dedication.
│   │
│   ├── pyproject.toml                  # Configuration for the Python package metadata.
│   │
│   ├── setup.py                        # Configuration for building Cython extensions.
│   │
│   ├── pixi.toml                       # Configuration for building this Python package
│   │                                   # as a Conda package.
│   │
│   └── src/trajectory_planning/        # All the source code of the
│                                       # `trajectory_planning` library.
│
├── tests/                          # Comprehensive test suite.
│   │
│   ├── test_planning.py                # Unit tests for trajectory planning.
│   │
│   ├── test_fuzz_performance.py        # Fuzzing performance tests.
│   │
│   ├── test_asan_fuzz.py               # AddressSanitizer integration tests.
│   │
│   └── test_tsan_fuzz.py               # ThreadSanitizer integration tests.
│
├── docs/                           # Comprehensive technical documentation.
│   │
│   ├── README.md                       # Entry point: high-level overview and links
│   │                                   # to all detailed documentation files.
│   │
│   ├── 01-concept.md                   # High-level conceptual architecture,
│   │                                   # functional/non-functional requirements,
│   │                                   # and foundational design decisions.
│   │
│   ├── 02-rationale.md                 # Algorithmic choices and mathematical rationale, 
│   │                                   # contrasting selected methods with alternatives.
│   │
│   ├── 03-system-architecture.md       # Runtime execution flow, component responsibilities,
│   │                                   # and typed I/O contracts.
│   │
│   ├── 04-mathematical-formulation.md  # Step-by-step mathematical derivation of the pipeline, 
│   │                                   # including state spaces, equations, and conventions.
│   │
│   ├── 05-dependencies.md              # Build-time and runtime environment requirements.
│   │
│   └── 06-project-structure.md         # Logical organization of the repository (you are here).
│
├── pixi.toml                       # Pixi environment configuration for installing 
│                                   # the project for development.
│
└── pixi.lock                       # Fully resolved and reproducible dependency lockfile 
                                    # for installing the project for development.
```

<!--    
    ================================================================================================
-->

## `trajectory_planning` Library Layout

```sh
src/trajectory_planning/
│
├── __init__.py         # [Python]
│                       # Public API entry point: re-exports `plan_trajectory`,
│                       # `TrajectoryPlanningInput`, and `Trajectory`
│
├── _core_wrapper.pyx   # [Cython: implementation]
│                       # Python wrapper over C-core: strict input validation, 
│                       # calls IK and kinodynamics in nogil,
│                       # assembles final Trajectory object
│
├── _core_wrapper.pyi   # Type stubs with signatures and docstrings for the
│                       # compiled `_core_wrapper` module, so that IDEs and type
│                       # checkers can show hints and autocompletion.
│
├── py.typed            # Marker file (PEP 561) telling type checkers
│                       # that the package ships type information.
│
├── types/              # Subpackage with types and validators
│   │
│   ├── __init__.py                 # [Python]
│   │                               # Re-exports dataclasses from `dataclasses.py`
│   │
│   ├── dataclasses.py              # [Python]
│   │                               # Dataclass containers `TrajectoryPlanningInput` (input)
│   │                               # and `Trajectory` (output) with `__post_init__`
│   │                               # validation of all fields
│   │
│   └── utils.py                    # [Python]
│                                   # Validation functions: float64, C-contiguous, finite, 
│                                   # SE(3) (R orthogonality, det = 1), triangle inequality 
│                                   # for inertia tensors, monotonic time-grid
│
└── _core/              # Pure C-core (Cython, nogil, no Python API)
    │
    ├── __init__.py                 # [Python]
    │                               # Empty package marker — required for Cython to resolve
    │                               # .pxd files during compilation
    │
    ├── inverse_kinematics/         # Inverse kinematics module
    │   │
    │   ├── __init__.py                 # [Python]
    │   │                               # Empty package marker — required for Cython to resolve
    │   │                               # .pxd files during compilation
    │   │
    │   ├── __init__.pxd                # [Cython: declaration]
    │   │                               # Signature of `compute_inverse_kinematics`
    │   │
    │   ├── __init__.pyx                # [Cython: implementation]
    │   │                               # Orchestrates IK iterations: precompute DH -> FK 
    │   │                               # -> SE(3) error -> Jacobian -> DLS -> clamp to pos-limits
    │   │
    │   ├── forward_kinematics.pxd      # [Cython: declaration]
    │   │                               # Signature of `compute_forward_kinematics`
    │   │
    │   ├── forward_kinematics.pyx      # [Cython: implementation]
    │   │                               # Forward kinematics: sequential multiplication of 
    │   │                               # six 4x4 DH matrices with accumulation into T
    │   │
    │   ├── jacobian.pxd                # [Cython: declaration]
    │   │                               # Signature of `compute_jacobian`
    │   │
    │   ├── jacobian.pyx                # [Cython: implementation]
    │   │                               # Geometric Jacobian 6x6 in base frame via 
    │   │                               # z_{i-1} x (p_n - p_{i-1}) for revolute joints
    │   │
    │   ├── damped_least_squares.pxd    # [Cython: declaration]
    │   │                               # Signature of `compute_damped_least_squares`
    │   │
    │   ├── damped_least_squares.pyx    # [Cython: implementation]
    │   │                               # Solves delta_q = J^T (J J^T + lambda^2 I)^{-1} e
    │   │                               # via Cholesky decomposition (L L^T) +
    │   │                               # forward/backward substitution
    │   │
    │   ├── utils.pxd                   # [Cython: declaration]
    │   │                               # Signatures of `precompute_dh_workspace` 
    │   │                               # and `compute_se3_error`
    │   │
    │   └── utils.pyx                   # [Cython: implementation]
    │                                   # SE(3) pose error via SO(3) logarithmic map (axis-angle) 
    │                                   # in base frame; precomputes sin/cos of
    │                                   # (a, d, alpha) for all 6 joints
    │
    └── kinodynamic_trajectory/     # Trajectory planning and time-scaling module
        │
        ├── __init__.py                     # [Python]
        │                                   # Empty package marker — required for Cython to resolve
        │                                   # .pxd files during compilation
        │
        ├── __init__.pxd                    # [Cython: declaration]
        │                                   # Signature of `compute_kinodynamic_trajectory`
        │                                   # 
        ├── __init__.pyx                    # [Cython: implementation]
        │                                   # Iterative kinodynamic time-scaling:
        │                                   # interpolation -> RNEA in prange(OpenMP) 
        │                                   # -> feasibility check 
        │                                   # -> T_new = T_old * sqrt(v_max) * safety
        │
        ├── trajectory_interpolation.pxd    # [Cython: declaration]
        │                                   # Signature of `interpolate_trajectory`
        │
        ├── trajectory_interpolation.pyx    # [Cython: implementation]
        │                                   # Quintic polynomial 
        │                                   # s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5, 
        │                                   # ensuring C^2-continuity (q, q_dot, q_ddot continuous) 
        │                                   # with zero boundary velocities and accelerations
        │
        ├── inverse_dynamics.pxd            # [Cython: declaration]
        │                                   # Signature of `compute_inverse_dynamics`
        │
        ├── inverse_dynamics.pyx            # [Cython: implementation]
        │                                   # Recursive Newton-Euler Algorithm (RNEA) with O(n) complexity:
        │                                   # forward pass (omega, omega_dot, v_dot, v_dot_com) and 
        │                                   # backward pass (f, n, tau = n_z)
        │
        ├── trajectory_feasibility.pxd      # [Cython: declaration]
        │                                   # Signature of `compute_trajectory_feasibility`
        │
        └── trajectory_feasibility.pyx      # [Cython: implementation]
                                            # Finds maximum violation ratio across all nodes and joints:
                                            # |q_dot| / q_dot_max, |q_ddot| / q_ddot_max, |tau| / tau_max, 
                                            # position limit violations
```

<!--    
    ================================================================================================
-->
