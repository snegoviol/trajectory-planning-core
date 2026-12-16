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

## Project Structure at a Glance

```sh
trajectory-planning-core/
├── README.md                       # General project overview (you are here).
│
├── recipes/trajectory-planning/    # Conda recipe for building and installing the project
│                                   # as a dependency via `pixi build`.
│
├── tests/                          # Comprehensive test suite
│
├── docs/                           # Comprehensive technical documentation.
│
├── LICENSES/                       # Full texts of all licenses used in the project.
│
├── LICENSE.txt                     # Licensing overview: which license applies 
│                                   # to which files.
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

| **Component**               | **Requirement**   |
| :-------------------------- | :---------------- |
| **Operating System**        | `GNU/Linux`-based |
| **Package Management Tool** | [`Pixi`](https://pixi.prefix.dev/latest/#installation) with `pixi-build` feature enabled |

<!--    
    ================================================================================================
-->

### II. Runtime Dependencies

The following dependencies are automatically installed when installing the package. Manual installation is not required. However, the versions available in the project environment must satisfy the specified constraints.

| **Dependency** | **Version Requirement** |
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

| **Component**               | **Requirement**                |
| :-------------------------- | :----------------------------- |
| **CPU**                     | Supports `x86_64` architecture |
| **Operating System**        | `GNU/Linux`-based              |
| **Package Management Tool** | [`Pixi`](https://pixi.prefix.dev/latest/#installation) |

> **Note:**  
> These are not strict requirements, but rather the baseline environment where the code is 
guaranteed to run out of the box. Alternative setups are possible but may require manual 
configuration.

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
See [LICENSE.txt](LICENSE.txt) for details.

<!--    
    ================================================================================================
-->
