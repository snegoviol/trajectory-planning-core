# ==================================================================================================
# 
# Copyright (c) 2026 Ilya Snegov
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
# http://www.apache.org/licenses/LICENSE-2.0
# 
# ==================================================================================================
# recipes/trajectory-planning/setup.py
# ==================================================================================================

from pathlib import Path
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy

# ==================================================================================================

PACKAGE_ROOT = Path("src/trajectory_planning")
IK = PACKAGE_ROOT / "_core" / "inverse_kinematics"
KT = PACKAGE_ROOT / "_core" / "kinodynamic_trajectory"

pyx_sources = [
    str(PACKAGE_ROOT / "_core_wrapper.pyx"),
    *[str(p) for p in IK.glob("*.pyx")],
    *[str(p) for p in KT.glob("*.pyx")],
]

# ==================================================================================================

extensions = []

for pyx_path in pyx_sources:
    # Convert file path to fully-qualified module name.
    # Example: "src/trajectory_planning/_core/inverse_kinematics/utils.pyx" 
    # -> "trajectory_planning._core.inverse_kinematics.utils"
    rel_path = Path(pyx_path).relative_to(Path("src"))
    module_name = str(rel_path.with_suffix("")).replace("/", ".")

    extensions.append(
        Extension(
            name=module_name,
            sources=[pyx_path],
            include_dirs=[
                str(PACKAGE_ROOT),
                str(IK),
                str(KT),
                numpy.get_include()
            ],
            language="c",

            # --------------------------------------------------------------------------------------
            # Configuration 1: RELEASE BUILD (for production and benchmarking)
            # --------------------------------------------------------------------------------------
            extra_compile_args = [
                "-O3",                      # Maximum optimization level
                "-march=native",            # Use all CPU instructions available on the build machine
                "-DNDEBUG",                 # Disable assert() calls in C code
                "-fopenmp",                 # Enable OpenMP for parallel loops
                "-pthread",                 # Enable POSIX threads support
                "-fvisibility=hidden",      # Hide internal symbols from the shared library
            ],
            extra_link_args = [
                "-fopenmp",                 # Link OpenMP runtime
                "-pthread",                 # Link pthread library
            ],

            # # --------------------------------------------------------------------------------------
            # # Configuration 2: ASAN BUILD (for memory error detection)
            # # --------------------------------------------------------------------------------------
            # extra_compile_args = [
            #     "-O0",                      # Disable optimizations to preserve accurate stack traces
            #     "-g",                       # Include debug symbols
            #     "-fsanitize=address",       # Enable AddressSanitizer (heap/stack overflow, use-after-free)
            #     "-fno-omit-frame-pointer",  # Keep frame pointers for readable ASan reports
            #     "-fopenmp",                 # Enable OpenMP for parallel loops
            #     "-pthread",                 # Enable POSIX threads support
            # ],
            # extra_link_args = [
            #     "-fsanitize=address",       # Link ASan runtime
            #     "-g",                       # Include debug symbols in the binary
            #     "-fopenmp",                 # Link OpenMP runtime
            #     "-pthread",                 # Link pthread library
            # ],

            # # --------------------------------------------------------------------------------------
            # # Configuration 3: TSAN BUILD (for data race detection)
            # # --------------------------------------------------------------------------------------
            # extra_compile_args = [
            #     "-O0",                      # Disable optimizations to preserve accurate stack traces
            #     "-g",                       # Include debug symbols
            #     "-fsanitize=thread",        # Enable ThreadSanitizer (data races, deadlocks)
            #     "-fno-omit-frame-pointer",  # Keep frame pointers for readable TSan reports
            #     "-fopenmp",                 # Enable OpenMP for parallel loops
            #     "-pthread",                 # Enable POSIX threads support
            # ],
            # extra_link_args = [
            #     "-fsanitize=thread",        # Link TSan runtime
            #     "-g",                       # Include debug symbols in the binary
            #     "-fopenmp",                 # Link OpenMP runtime
            #     "-pthread",                 # Link pthread library
            # ],

        )
    )

# ==================================================================================================

setup(
    ext_modules=cythonize(
        extensions,
        compiler_directives = {
            "language_level": 3,
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
            "initializedcheck": False,
            "nonecheck": False,
            "profile": False,
            "linetrace": False,
        }
    ),
)

# ==================================================================================================
