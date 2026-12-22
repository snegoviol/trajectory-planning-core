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
# tests/test_tsan_fuzz.py
# ==================================================================================================
#
# IMPORTANT: BEFORE RUNNING THIS TEST
# 
# This test requires the Cython extension to be compiled with ThreadSanitizer.
# 
# 1. Open setup.py and locate the three build configurations.
# 2. COMMENT OUT the RELEASE BUILD configuration (Configuration 1).
# 3. UNCOMMENT the TSAN BUILD configuration (Configuration 3).
# 4. Reinstall the package.
#
# If TSan detects a data race, the process prints a detailed report to stderr and stops
# at the first report with exit code 66 (`halt_on_error=1` and `exitcode=66` in the
# `test-tsan` task of pixi.toml).
#
# ==================================================================================================

"""
THREADSANITIZER TESTING STRATEGY FOR TRAJECTORY PLANNING
========================================================

This test suite represents the Minimal Sufficient Set of stress tests required 
to expose data races in the parallel parts of the library. Unlike the logical 
tests, these tests do not try to prove that the planner is correct. Their job is
to drive every concurrent code path with as many different inputs as possible, 
while ThreadSanitizer (TSan) watches memory accesses from the outside.

Where can a race happen? The library has exactly two sources of concurrency:

- The inverse dynamics loop over trajectory nodes, parallelized with OpenMP 
  (`prange`) inside the kinodynamic scaling loop.
- The release of the GIL (`nogil`) around the whole C-level pipeline, which allows
  several Python threads to call `plan_trajectory` at the same time.

Why these specific 4 tests? They cover both sources without redundancy, ensuring 
the following core guarantees:

1. RANDOM INPUT FUZZING (test_random_inputs_fuzz)
   Guarantees: Thousands of random requests (reachable and unreachable targets,
   symmetric and asymmetric limits, tight and loose constraints, different node 
   counts) finish with a valid trajectory or with a documented `ValueError`, 
   never with a crash, and every returned trajectory is internally consistent.
   Why it's needed: Different inputs change the number of scaling iterations and the 
   size of the parallel loop. The test also verifies that enough requests reach 
   the parallel region. Targets that fail in inverse kinematics never execute it.

2. PARALLEL LOOP DETERMINISM (test_parallel_loop_is_deterministic)
   Guarantees: Repeating an identical request gives bit-identical results.
   Why it's needed: Every node is independent, so any difference between runs 
   points to shared scratch memory or a write outside the node's own slice.
   This detects races even in a build without TSan.

3. CONCURRENT CALLS FROM PYTHON THREADS (test_concurrent_calls_from_python_threads)
   Guarantees: Planning from several Python threads at once gives exactly the same 
   results as planning sequentially.
   Why it's needed: The GIL is released during planning, so any hidden global or 
   static state in the C code would be shared between calls. 

4. LARGE PARALLEL LOOP (test_large_trajectory_stress)
   Guarantees: A trajectory with tens of thousands of nodes is planned without errors,
   and its boundary nodes keep the exact boundary conditions.
   Why it's needed: A large loop gives OpenMP the maximum number of chunks to 
   distribute and the maximum chance for a race on the first or last node of a chunk.

INTERPRETING THREADSANITIZER REPORTS

ThreadSanitizer may report false positive data races on OpenMP loop variables. 
This can happen because TSan may not correctly recognize OpenMP synchronization 
performed by libgomp. GCC Bugzilla #55561 documents this limitation:
https://gcc.gnu.org/bugzilla/show_bug.cgi?id=55561

The Google Sanitizers Wiki explains why synchronization in non-instrumented code 
can cause false positive reports:
https://github.com/google/sanitizers/wiki/ThreadSanitizerCppManual

Cython guarantees that the loop variable `k` is private in the parallel loop. To 
check whether a warning is related to parallel execution, run the same test with 
a single OpenMP thread:

    pixi run test-tsan
    OMP_NUM_THREADS=1 pixi run test-tsan

If a report disappears with `OMP_NUM_THREADS=1`, it is caused by the OpenMP loop 
and must be compared against the known libgomp false positives above. If it stays,
it is unrelated to the OpenMP loop (for example, it comes from concurrent Python 
threads) and must be treated as a real race.

The `test-tsan` task runs TSan with `halt_on_error=1`, so the run stops at the first 
report and the remaining tests are not executed. A false positive of libgomp therefore 
hides everything that comes after it. After a stop, compare with `OMP_NUM_THREADS=1`
first, and fix the real races one by one.

The optional command line argument sets the number of fuzzing iterations 
(`pixi run test-tsan 500`). The random seed is fixed, so every failure is 
reproducible.

Note that with `OMP_NUM_THREADS=1` the determinism test cannot detect races between
OpenMP threads, because only one thread executes the loop.
"""

import sys
import random
import concurrent.futures
import numpy as np
from trajectory_planning import plan_trajectory

# ==================================================================================================

SEED = 22122026
NUM_FUZZ_ITERATIONS = 10_000
MIN_PARALLEL_REGION_RATIO = 0.3

# ==================================================================================================

def get_base_physical_parameters() -> dict:
    num_joints = 6
    
    dh_parameters = np.array([
        [0.0,     0.089,  np.pi/2],
        [-0.425,  0.0,    0.0],
        [-0.392,  0.0,    0.0],
        [0.0,     0.109,  np.pi/2],
        [0.0,     0.095, -np.pi/2],
        [0.0,     0.082,  0.0],
    ], dtype=np.float64)
    
    masses = np.array([3.700, 8.393, 2.275, 1.219, 1.219, 0.188], dtype=np.float64)
    
    centers_of_mass = np.zeros((num_joints, 3), dtype=np.float64)
    centers_of_mass[1] = [-0.2125, 0.0, 0.1360]
    centers_of_mass[2] = [-0.1961, 0.0, 0.0165]
    centers_of_mass[5] = [ 0.0000, 0.0,-0.0152]
    
    inertia_tensors = np.zeros((num_joints, 3, 3), dtype=np.float64)
    inertia_tensors[0] = np.diag([0.01497, 0.01497, 0.01041])
    inertia_tensors[1] = np.diag([0.13389, 0.13389, 0.01511])
    inertia_tensors[2] = np.diag([0.03122, 0.03122, 0.00410])
    inertia_tensors[3] = np.diag([0.00201, 0.00201, 0.00219])
    inertia_tensors[4] = np.diag([0.00183, 0.00183, 0.00219])
    inertia_tensors[5] = np.diag([8.06e-5, 8.06e-5, 1.32e-4])
    
    gravity = np.array([0.0, 0.0, -9.81], dtype=np.float64)
    
    return {
        "dh_parameters": dh_parameters,
        "masses": masses,
        "centers_of_mass": centers_of_mass,
        "inertia_tensors": inertia_tensors,
        "gravity": gravity,
    }

# ==================================================================================================

def forward_kinematics(joint_positions: np.ndarray, dh_parameters: np.ndarray) -> np.ndarray:
    """
    Compute the end-effector pose for the standard Denavit-Hartenberg convention.

    The function is used only to build reachable targets for the fuzzer, so that
    most requests pass inverse kinematics and reach the parallel region.

    Parameters
    ----------
    joint_positions : np.ndarray
        Joint angles of shape `(6,)`.
    dh_parameters : np.ndarray
        Parameters `[a_i, d_i, alpha_i]` of shape `(6, 3)`.

    Returns
    -------
    np.ndarray
        Homogeneous transformation matrix of shape `(4, 4)`.
    """
    pose = np.eye(4, dtype=np.float64)
    
    for theta, (a, d, alpha) in zip(joint_positions, dh_parameters):
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        pose = pose @ np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0.0,      sa,       ca,      d],
            [0.0,     0.0,      0.0,    1.0],
        ])
    
    return np.ascontiguousarray(pose)

# ==================================================================================================

def generate_random_inputs(rng: random.Random) -> dict:
    """
    Generate one random planning request.

    Parameters
    ----------
    rng : random.Random
        Source of randomness.

    Returns
    -------
    dict
        Keyword arguments for `plan_trajectory`.
    """
    num_joints = 6
    base_params = get_base_physical_parameters()
    
    # Randomize initial positions to create diverse execution paths through OpenMP regions
    initial_joint_positions = np.array(
        [rng.uniform(-3.0, 3.0) for _ in range(num_joints)], 
        dtype=np.float64
    )
    
    if rng.random() < 0.8:
        # Reachable target: pose of a random configuration, so that the parallel region is reached
        goal = np.array([rng.uniform(-3.0, 3.0) for _ in range(num_joints)], dtype=np.float64)
        target_pose = forward_kinematics(goal, base_params["dh_parameters"])
    else:
        # Arbitrary target: often unreachable, exercises the early exit before the parallel region
        target_pose = np.eye(4, dtype=np.float64)
        target_pose[0, 3] = rng.uniform(0.1, 0.9)
        target_pose[1, 3] = rng.uniform(-0.6, 0.6)
        target_pose[2, 3] = rng.uniform(0.1, 0.9)
    
    # Randomize constraints to vary the computational load on parallel sections
    constraints = np.zeros((num_joints, 8), dtype=np.float64)
    
    for j in range(num_joints):
        tau = 150.0 if j < 3 else 28.0
        constraints[j] = [
            -3.14, 3.14,
            -rng.choice([0.05, 0.5, 3.0]), rng.choice([0.05, 0.5, 3.0]),
            -rng.choice([0.1, 1.0, 10.0]), rng.choice([0.1, 1.0, 10.0]),
            -tau * rng.choice([0.5, 1.0]), tau * rng.choice([0.5, 1.0]),
        ]
    
    return {
        "initial_joint_positions": initial_joint_positions,
        "target_pose": target_pose,
        "dh_parameters": base_params["dh_parameters"],
        "constraints": constraints,
        "masses": base_params["masses"],
        "centers_of_mass": base_params["centers_of_mass"],
        "inertia_tensors": base_params["inertia_tensors"],
        "gravity": base_params["gravity"],
        "trajectory_duration": rng.uniform(0.1, 10.0),
        # Larger step counts create more parallel loop iterations for TSan to analyze
        "num_trajectory_steps": rng.randint(100, 1000),
        "ik_max_iterations": rng.choice([10, 50, 100, 500]),
        "ik_tolerance": 1e-6,
        "ik_damping": rng.uniform(0.01, 0.5),
        "max_scaling_iterations": rng.choice([5, 20, 50]),
        "scaling_safety_margin": rng.uniform(1.01, 1.5),
    }

# ==================================================================================================

def classify_error(message: str) -> str:
    """
    Map a `ValueError` message of `plan_trajectory` to a pipeline stage.

    Parameters
    ----------
    message : str
        Error message.

    Returns
    -------
    str
        One of `"ik"`, `"scaling"`, `"infeasible"`. Any other message raises `AssertionError`.
    """
    if "Inverse kinematics failed" in message:
        return "ik"
    if "Kinodynamic scaling failed" in message:
        return "scaling"
    if "infeasible at any duration" in message:
        return "infeasible"
    raise AssertionError(f"Unexpected ValueError: {message}")

# ==================================================================================================

def assert_trajectory_is_consistent(inputs: dict, result) -> None:
    """
    Assert that a returned trajectory is complete and satisfies the boundary conditions.

    Parameters
    ----------
    inputs : dict
        Keyword arguments used to plan the trajectory.
    result : Trajectory
        Planned trajectory.

    Raises
    ------
    AssertionError
        If shapes, boundary conditions or limits are violated.
    """
    expected_nodes = inputs["num_trajectory_steps"] + 1
    constraints = inputs["constraints"]
    
    assert result.time.shape == (expected_nodes,), "Time grid has a wrong shape"
    assert result.positions.shape == (expected_nodes, 6), "Positions have a wrong shape"
    assert result.torques.shape == (expected_nodes, 6), "Torques have a wrong shape"
    
    assert np.array_equal(result.positions[0], inputs["initial_joint_positions"]), "Wrong start"
    assert np.all(result.velocities[[0, -1]] == 0.0), "Boundary velocities must be zero"
    assert np.allclose(result.accelerations[[0, -1]], 0.0, atol=1e-9), "Boundary accelerations must be zero"
    
    # Every node must be written by the parallel loop, so no node may keep a NaN or stale value.
    assert np.all(np.isfinite(result.torques)), "Some torques were not written"
    
    for values, lo, hi in (
        (result.velocities, 2, 3),
        (result.accelerations, 4, 5),
        (result.torques, 6, 7),
    ):
        assert np.all(values <= constraints[:, hi] * (1.0 + 1e-6) + 1e-9), "Upper limit exceeded"
        assert np.all(values >= constraints[:, lo] * (1.0 + 1e-6) - 1e-9), "Lower limit exceeded"

# ==================================================================================================

def get_fixed_valid_inputs(num_steps: int) -> dict:
    base_params = get_base_physical_parameters()
    
    constraints = np.array([
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -180.0, 180.0],
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -180.0, 180.0],
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -180.0, 180.0],
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -28.0,  28.0],
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -28.0,  28.0],
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -28.0,  28.0],
    ], dtype=np.float64)
    
    target_pose = np.eye(4, dtype=np.float64)
    target_pose[0, 3] = 0.4
    target_pose[1, 3] = 0.3
    target_pose[2, 3] = 0.6
    
    return {
        "initial_joint_positions": np.zeros(6, dtype=np.float64),
        "target_pose": target_pose,
        "dh_parameters": base_params["dh_parameters"],
        "constraints": constraints,
        "masses": base_params["masses"],
        "centers_of_mass": base_params["centers_of_mass"],
        "inertia_tensors": base_params["inertia_tensors"],
        "gravity": base_params["gravity"],
        "trajectory_duration": 2.0,
        "num_trajectory_steps": num_steps,
        "ik_max_iterations": 800,
        "ik_tolerance": 1e-6,
        "ik_damping": 0.1,
        "max_scaling_iterations": 80,
        "scaling_safety_margin": 1.1,
    }

# ==================================================================================================

def plan_or_error(inputs: dict) -> tuple:
    """
    Plan a trajectory and convert the outcome to a comparable value.

    Parameters
    ----------
    inputs : dict
        Keyword arguments for `plan_trajectory`.

    Returns
    -------
    tuple
        `("ok", time, positions, velocities, accelerations, torques)` or `("error", message)`.
    """
    try:
        r = plan_trajectory(**inputs)
    except ValueError as e:
        return ("error", str(e))
    return ("ok", r.time, r.positions, r.velocities, r.accelerations, r.torques)


def outcomes_are_identical(a: tuple, b: tuple) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == "error":
        return a[1] == b[1]
    return all(np.array_equal(x, y) for x, y in zip(a[1:], b[1:]))

# ==================================================================================================

def test_random_inputs_fuzz(num_iterations: int = NUM_FUZZ_ITERATIONS):
    rng = random.Random(SEED)
    counts = {"ok": 0, "ik": 0, "scaling": 0, "infeasible": 0}
    
    print(f"Starting TSan fuzz test for {num_iterations} iterations (seed {SEED})...")
    print("If TSan detects a data race, it will print a report but continue execution.\n")
    
    for i in range(num_iterations):
        inputs = generate_random_inputs(rng)
        
        try:
            result = plan_trajectory(**inputs)
        except ValueError as e:
            # Expected logical failures are fine, but they must be documented ones
            counts[classify_error(str(e))] += 1
        except Exception as e:
            raise AssertionError(f"Iteration {i+1}: unexpected {type(e).__name__} - {e}")
        else:
            counts["ok"] += 1
            assert_trajectory_is_consistent(inputs, result)
        
        # Progress indicator
        if (i + 1) % 100 == 0:
            print(f"Completed {i + 1}/{num_iterations} iterations.")
    
    print(f"\nOutcomes: {counts}")
    
    # Requests rejected by inverse kinematics never execute the parallel loop.
    reached = num_iterations - counts["ik"]
    assert reached >= MIN_PARALLEL_REGION_RATIO * num_iterations, (
        f"Only {reached}/{num_iterations} requests reached the parallel region"
    )
    assert counts["ok"] > 0, "No request produced a trajectory"

# ==================================================================================================

def test_parallel_loop_is_deterministic(num_repeats: int = 30):
    inputs = get_fixed_valid_inputs(num_steps=2000)
    reference = plan_or_error(inputs)
    
    assert reference[0] == "ok", f"Reference request failed: {reference}"
    
    for i in range(num_repeats):
        outcome = plan_or_error(get_fixed_valid_inputs(num_steps=2000))
        assert outcomes_are_identical(reference, outcome), f"Run {i+1} differs from the reference"

# ==================================================================================================

def test_concurrent_calls_from_python_threads(num_threads: int = 8, calls_per_thread: int = 6):
    total = num_threads * calls_per_thread
    
    # Requests are built from fixed seeds so that the sequential and the concurrent run
    # receive exactly the same data.
    def make(index: int) -> dict:
        return generate_random_inputs(random.Random(SEED + index))
    
    expected = [plan_or_error(make(i)) for i in range(total)]
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as pool:
        actual = list(pool.map(lambda i: plan_or_error(make(i)), range(total)))
    
    for i in range(total):
        assert outcomes_are_identical(expected[i], actual[i]), (
            f"Concurrent result {i} differs from the sequential one"
        )

# ==================================================================================================

def test_large_trajectory_stress(num_steps: int = 50_000):
    inputs = get_fixed_valid_inputs(num_steps=num_steps)
    result = plan_trajectory(**inputs)
    
    assert result.time.shape == (num_steps + 1,), "Time grid has a wrong shape"
    assert np.all(np.diff(result.time) > 0.0), "Time grid must be strictly increasing"
    assert_trajectory_is_consistent(inputs, result)

# ==================================================================================================

def run_all_tests(num_fuzz_iterations: int):
    tests = [
        lambda: test_random_inputs_fuzz(num_fuzz_iterations),
        test_parallel_loop_is_deterministic,
        test_concurrent_calls_from_python_threads,
        test_large_trajectory_stress,
    ]
    names = [
        "test_random_inputs_fuzz",
        "test_parallel_loop_is_deterministic",
        "test_concurrent_calls_from_python_threads",
        "test_large_trajectory_stress",
    ]
    
    passed = 0
    failed = 0
    
    print("Running TSan stress tests...\n" + "-" * 80)
    
    for name, test in zip(names, tests):
        try:
            test()
            print(f"[PASS] {name}")
            passed += 1
        except AssertionError as e:
            print(f"[FAIL] {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"[ERROR] {name}: Unexpected {type(e).__name__} - {e}")
            failed += 1
    
    print("-" * 80)
    print(f"Results: {passed} passed, {failed} failed")
    print("Check stderr for any TSan race reports.")
    
    if failed > 0:
        sys.exit(1)

# ==================================================================================================

if __name__ == "__main__":
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else NUM_FUZZ_ITERATIONS
    run_all_tests(num_fuzz_iterations=iterations)

# ==================================================================================================
