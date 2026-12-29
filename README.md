<!--    
    ================================================================================================
    
    Copyright (c) 2026 Ilya Snegov
    
    Dedicated to the public domain under the Creative Commons
    CC0 1.0 Universal Public Domain Dedication (the "Dedication").
    You may obtain a copy of the Dedication at
    
    https://creativecommons.org/publicdomain/zero/1.0/legalcode.en

    ================================================================================================
    README.md
    ================================================================================================
-->

# Trajectory Planning Core

> *An educational project demonstrating how to build a high-performance trajectory planning library 
with Python/Cython. While designed for learning, its architecture — DLS inverse kinematics, 
RNEA inverse dynamics, and iterative kinodynamic time-scaling — 
provides a solid foundation for real-world projects.*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](#license)
[![License: CC0-1.0](https://img.shields.io/badge/License-CC0--1.0-blue.svg)](#license)

<!--    
    ================================================================================================
-->

## Performance

**Configuration**

| | |
| :-------------------------- | :--------------------------------------- |
| **CPU**                     | `AMD Ryzen 7 5800H with Radeon Graphics` |
| **Operating system**        | `Ubuntu 26.04`                           |
| **Kernel**                  | `Linux 7.0.0`                            |
| **C standard library**      | `Glibc 2.43`                             |
| **Python implementation**   | `CPython 3.15.2`                         |
| **C compiler**              | `GCC 15.3.0`                             |
| **OpenMP threads**          | `16`                                     |

**Results** (median per request)

| | |
| :-------------------------------------------------- | :-------------------- |
| **Planning a 200-step trajectory**                  | $0.49\ \text{ms}$     |
| **Planning a 1000-step trajectory**                 | $0.55\ \text{ms}$     |
| **Planning a 20000-step trajectory**                | $3.05\ \text{ms}$     |
| **Rejection of an infeasible request**              | $0.44\ \text{ms}$     |
| **Additional cost of one trajectory node**          | $0.13\ \mu\text{s}$   |

> **Want more details?**  
> The [documentation](./docs/README.md) covers:
> - the concept, functional requirements and foundational design decisions;
> - the rationale for the chosen algorithms (DLS, Cholesky, quintic, RNEA, heuristic scaling) versus their alternatives;
> - the runtime flow, component responsibilities and typed contracts of every pipeline stage;
> - the full mathematical formulation: state spaces, governing equations and coordinate conventions;
> - dependencies and environment requirements;
> - the project structure, with the Python validation boundary separated from the `nogil` Cython core;
> - performance benchmarks with methodology.

<!--    
    ================================================================================================
-->

## Project Structure at a Glance

```sh
trajectory-planning-core/
├── README.md                       # General project overview (you are here).
│
├── LICENSE.txt                     # Licensing overview: states which license applies
│                                   # to which files and to the conda package.
│
├── LICENSES/                       # Full texts of all licenses used in the project.
│
├── recipes/trajectory-planning/    # Conda recipe for building and installing the project
│                                   # as a dependency via `pixi build`.
│
├── tests/                          # Comprehensive test suite.
│
├── docs/                           # Comprehensive technical documentation.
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

## Installation as a Dependency

### I. Prerequisites

| **Parameter**               | **Value**                                |
| :-------------------------- | :--------------------------------------- |
| **Operating system**        | `GNU/Linux`-based                        |
| **Package management tool** | `Pixi` with `pixi-build` feature enabled |

> **Note on supported platforms:**  
> The package contains C extensions (generated from Cython) that are compiled on your machine 
> during installation. The development and testing were carried out on the environment described in 
> [Installation for Development](#installation-for-development), i.e. on `x86_64` `GNU/Linux`; 
> this is the only platform where the build is verified.  
> As a consequence:
> - **The built package is machine-specific.**  
> It is compiled with `-march=native`, so it may use any instruction set available on the CPU 
> of the build machine. It is also tied to the operating system and Python version it was built for.
> - **Building on Windows is not supported.**  
> The build configuration uses flags specific to the GCC and Clang toolchains that the MSVC toolchain 
> does not understand, POSIX threads are not available there natively, and `setup.py` assumes POSIX path separators.
> - **Building on `GNU/Linux` on ARM and on macOS is untested.**  
> Since these are POSIX systems with GCC or Clang toolchains, the package should compile there in 
> principle, but no tests have been carried out, and manual changes to the build configuration may be required.

<!--    
    ================================================================================================
-->

### II. Runtime Dependencies

The following dependencies are automatically installed when installing the package. Manual installation is not required. However, the versions available in the project environment must satisfy the specified constraints.

| **Dependency** | **Version requirement** |
| :------------- | :---------------------- |
| **`CPython`**  | >= 3.15.2, < 3.16.0     |
| **`NumPy`**    | >= 2.5.5, < 3.0         |

<!--    
    ================================================================================================
-->

### III. Adding the package

To install `trajectory-planning`, run:

```sh
pixi add \
    --git https://github.com/snegoviol/trajectory-planning-core \
    --subdirectory recipes/trajectory-planning \
    trajectory-planning
```

### IV. Usage

Once the package is installed, you can start using it in your project. Basic usage examples are provided in the module's built-in documentation, which you can view in one of two ways:

- To view it directly in the terminal, run:

    ```sh
    pixi run python -c "import trajectory_planning; help(trajectory_planning)"
    ```

- To view it directly in the source code, refer to the  
[`recipes/trajectory-planning/src/trajectory_planning/__init__.py`](recipes/trajectory-planning/src/trajectory_planning/__init__.py).

<!--    
    ================================================================================================
-->

## Installation for Development

### I. Prerequisites

| **Parameter**               | **Value**      |
| :-------------------------- | :------------- |
| **CPU architecture**        | `x86_64`       |
| **Operating system**        | `Ubuntu 26.04` |
| **Kernel**                  | `Linux 7.0.0`  |
| **C standard library**      | `Glibc 2.43`   |
| **Package management tool** | `Pixi 0.87.0`  |

> **Note on the strictness of the prerequisites:**  
> These are not strict requirements for running the code in general, but rather the requirements 
> for reproducing the environment in which the code was developed and, as a consequence, in which 
> it is guaranteed to run out of the box. Alternative setups are possible but may require manual 
> configuration.

> **Note on obtaining the baseline environment:**  
> - **CPU architecture:** this is a hardware requirement, so it can not be satisfied by downloading 
> or installing anything. Just use a computer whose processor supports the `x86_64` 
> (a.k.a. `amd64`) architecture.  
> - **Operating system, Kernel, C standard library:** these are software requirements, so they 
> can be satisfied simply by installing [Ubuntu 26.04](https://releases.ubuntu.com/resolute/), which 
> ships `Glibc 2.43` and `Linux`. The kernel version on your machine may differ, since it changes 
> with system updates. This is generally not a concern: `Linux` strives to keep its system call 
> interface backward compatible, and this package and its dependencies are user-space code that 
> talks to the kernel through `Glibc`.
> - **Package management tool:** this is a software requirement, so it can be satisfied simply by 
> installing [Pixi](https://pixi.prefix.dev/latest/installation/). The default installer fetches the 
> latest release. To get the exact version from the table, either pass it to the installer:
>
>   ```sh
>   curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=v0.87.0 bash
>   ```
>
>   or, if Pixi is already installed, update (or downgrade) it to that exact version:
>
>   ```sh
>   pixi self-update --version 0.87.0
>   ```

<!--    
    ================================================================================================
-->

### II. Setup

1. **Clone the repository**

    ```sh
    git clone https://github.com/snegoviol/trajectory-planning-core.git
    cd trajectory-planning-core
    ```

2. **Install dependencies**

    ```sh
    pixi install
    ```

3. **Activate environment**

    ```sh
    pixi shell
    ```

<!--    
    ================================================================================================
-->

### III. Next Steps

Once the environment is activated, you are ready to develop. You can:

- Import and use the high-level `plan_trajectory` function in Python applications.
- Modify the pipeline to your specific needs.
- Run unit tests, fuzzing benchmarks, and sanitizer checks via `pixi run`.
- Profile performance and iterate on optimizations.

<!--    
    ================================================================================================
-->

## License

Each file in this repository is licensed under one of the following licenses:

- [Apache License, Version 2.0](LICENSES/Apache-2.0.txt),
- [Creative Commons CC0 1.0 Universal Public Domain Dedication](LICENSES/CC0-1.0.txt).

The applicable license is stated in the header comment of each file. 

The `trajectory-planning` conda package, built from the [corresponding recipe](recipes/trajectory-planning), 
is licensed under both of the licenses above. See [LICENSE.txt](LICENSE.txt) for details.

<!--    
    ================================================================================================
-->
