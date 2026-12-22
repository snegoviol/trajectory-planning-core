<!--    
    ================================================================================================
    
    Copyright (c) 2026 Ilya Snegov
    
    Dedicated to the public domain under the Creative Commons
    CC0 1.0 Universal Public Domain Dedication (the "Dedication").
    You may obtain a copy of the Dedication at
    
    https://creativecommons.org/publicdomain/zero/1.0/legalcode.en

    ================================================================================================
    docs/README.md
    ================================================================================================
-->

# Trajectory Planning Core

> *This directory holds the full technical documentation for the Trajectory Planning Core. 
This file serves as its entry point: it gives a high-level overview of the system's capabilities 
and benchmark results, then points to the documentation covering each layer of abstraction, 
from mathematical foundations to the runtime behavior of the Cython-optimized API.*

<!--    
    ================================================================================================
-->

## I. Project Overview

Trajectory Planning Core is a high-performance, dynamically feasible trajectory generation library 
for 6-DOF serial robotic manipulators. Implemented in Cython with zero-copy memory views and OpenMP 
parallelization, it orchestrates a complete, validated planning pipeline: resolving inverse kinematics, 
generating smooth kinematic paths, and iteratively scaling the trajectory duration until all physical 
joint constraints (position, velocity, acceleration, and torque) are satisfied at every discrete time node.

| Capability | Description |
| :--------- | :---------- |
| **High-performance execution** | Core algorithms run entirely without the Python GIL (`nogil`), utilizing typed memory views, flattened array indexing, and fully unrolled $4 \times 4$ matrix math for minimal computational overhead. |
| **Robust inverse kinematics** | A Damped Least Squares (Levenberg-Marquardt) solver computes the target configuration using a base-frame geometric Jacobian and $SE(3)$ logarithmic map error, with automatic clamping to joint position limits at each iteration. |
| **$C^2$ continuous interpolation** | Quintic polynomial path generation ($s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$) guarantees smooth position, velocity, and acceleration profiles, explicitly enforcing zero boundary conditions for velocity and acceleration (rest-to-rest motion). |
| **Parallel inverse dynamics** | An $O(n)$ Recursive Newton-Euler Algorithm (RNEA) computes exact joint torques for the entire trajectory, parallelized across discrete time nodes using OpenMP (`prange` with static scheduling). |
| **Iterative kinodynamic scaling** | An automatic time-scaling loop ($T_{new} = T_{old} \cdot \sqrt{v_{max}} \cdot \text{margin}$) resolves dynamic constraint violations by evaluating the maximum ratio of actual kinodynamic values against allowed physical limits. |
| **Strict mathematical validation** | Rigorous pre-flight checks ensure $SE(3)$ matrix orthogonality ($\det(R)=1$), positive-definite inertia tensors satisfying the physical triangle inequality, and strictly positive masses across C-contiguous `float64` arrays. |

<!--    
    ================================================================================================
-->

## II. Performance

Performance characteristics of the library are summarized below. All times are measured from Python 
with `time.perf_counter_ns()` and therefore include the validation of the input arrays and the allocation 
of the result. The garbage collector is disabled during the measurements, and a few warm-up calls are 
discarded before each of them.

**Configuration**

| Parameter               | Value                                    |
| :---------------------- | :--------------------------------------- |
| CPU                     | `AMD Ryzen 7 5800H with Radeon Graphics` |
| Operating system        | `Ubuntu 26.04`                           |
| Kernel                  | `Linux 7.0.0`                            |
| C standard library      | `Glibc 2.43`                             |
| Python implementation   | `CPython 3.15.2`                         |
| NumPy                   | `2.5.5`                                  |
| C compiler              | `GCC 15.3.0`                             |
| OpenMP threads          | `16`                                     |
| Robot model             | `6-DOF UR5-like manipulator`             |

> **Note on the parallelism:**  
> The number of OpenMP threads is not set by the library. It follows the OpenMP defaults and 
> equals the number of logical cores of the processor.

> **Note on the reported statistics:**  
> Only medians are reported. Higher percentiles depend on what else the machine is doing, so they 
> are not stable between runs. The benchmark prints them together with the maxima.

> **Note on the portability of the results:**  
> The library is compiled with `-march=native`, so the results depend on the processor it is 
> installed on.

> **Note on reproducing the results:**  
> To benchmark the library on your own hardware, run 
> [tests/test_fuzz_performance.py](../tests/test_fuzz_performance.py).

<!--    
    ================================================================================================
-->

**Planning time by trajectory size** (valid request, median of 300 calls)

| Steps     | Time               |
| :-------- | :----------------- |
| 50        | $0.48\ \text{ms}$  |
| 100       | $0.48\ \text{ms}$  |
| 200       | $0.49\ \text{ms}$  |
| 500       | $0.51\ \text{ms}$  |
| 1000      | $0.55\ \text{ms}$  |
| 5000      | $0.81\ \text{ms}$  |
| 20000     | $3.05\ \text{ms}$  |

A straight line fitted to the medians gives a fixed cost of $0.42\ \text{ms}$ per request 
and $0.13\ \mu\text{s}$ per trajectory node ($R^2 = 0.986$). The large part is dominated by the validation of 
the inputs, so short trajectories cost almost the same as trajectories of a few hundred steps.

<!--    
    ================================================================================================
-->

**Planning time by pipeline outcome** (200 steps, median of 300 calls)

| Scenario                                     | Time               |
| :------------------------------------------- | :----------------- |
| Success, no scaling needed                   | $0.49\ \text{ms}$  |
| Success, torque limit forces scaling         | $0.53\ \text{ms}$  |
| Success, tighter torque limit                | $0.59\ \text{ms}$  |
| Failure: scaling did not converge            | $0.44\ \text{ms}$  |
| Failure: infeasible at any duration          | $0.44\ \text{ms}$  |
| Failure: unreachable target                  | $0.82\ \text{ms}$  |

A rejected request is never more expensive than a successful one, except for an unreachable target, 
where inverse kinematics uses all of its 800 iterations before it gives up.

<!--    
    ================================================================================================
-->

**Mixed random workload** (10,000 seeded random requests)

| Outcome                         | Share      | Time (median)      |
| :------------------------------ | :--------- | :----------------- |
| Trajectory planned              | $83.8\%$   | $0.52\ \text{ms}$  |
| Inverse kinematics failed       | $16.2\%$   | $5.2\ \text{ms}$   |

The requests combine random start configurations, random targets, loose and tight limits and 
between 50 and 200 steps. Every target is the pose of a random configuration, so it is reachable, and 
each failure of inverse kinematics is a failure of the solver to converge within the iteration 
limit of the benchmark (`10000` iterations). The requests are executed one after another and give 
a throughput of $485$ requests per second.

<!--    
    ================================================================================================
-->

## III. Documentation Overview

Each file focuses on a specific layer of abstraction, ranging from the high-level conceptual architecture to the rigorous mathematical derivation of the algorithms.

- To understand the high-level conceptual architecture, functional requirements,  
and foundational design decisions, see [01-concept.md](01-concept.md).

- To explore the mathematical and algorithmic justification for the chosen methods (DLS, Cholesky, Quintic,  
RNEA, heuristic scaling) versus their alternatives, see [02-algorithmic-rationale.md](02-algorithmic-rationale.md).

- To review the runtime execution flow, component responsibilities, and typed input/output contracts  
for each pipeline stage, see [03-system-architecture.md](03-system-architecture.md).

- To dive into the rigorous, step-by-step mathematical derivation of the pipeline, including state spaces,  
governing equations, and coordinate conventions, see [04-mathematical-formulation.md](04-mathematical-formulation.md).

- To review the build-time and runtime environment requirements,  
see [05-dependencies.md](05-dependencies.md).

- To understand the logical organization of the repository, detailing the strict separation between  
the Python API validation boundary and the `nogil` Cython core, see [06-project-structure.md](06-project-structure.md).

<!--    
    ================================================================================================
-->
