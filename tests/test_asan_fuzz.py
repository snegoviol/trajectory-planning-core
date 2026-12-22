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
# tests/test_asan_fuzz.py
# ==================================================================================================
#
# IMPORTANT: BEFORE RUNNING THIS TEST
# 
# This test requires the Cython extension to be compiled with AddressSanitizer.
# 
# 1. Open setup.py and locate the three build configurations.
# 2. COMMENT OUT the RELEASE BUILD configuration (Configuration 1).
# 3. UNCOMMENT the ASAN BUILD configuration (Configuration 2).
# 4. Reinstall the package.
#
# If ASan detects a memory error (heap-buffer-overflow, use-after-free, etc.),
# the process will abort immediately and print a detailed report to stderr.
#
# ==================================================================================================

"""
ADDRESSSANITIZER TESTING STRATEGY FOR TRAJECTORY PLANNING
=========================================================

This test suite represents the Minimal Sufficient Set of stress tests required 
to expose memory errors in the C-level code of the library. Unlike the logical 
tests, these tests do not try to prove that the planner is correct. Their job is
to drive every code path that touches raw memory with as many different inputs as 
possible, while AddressSanitizer (ASan) watches every access from the outside.

Where can a memory error happen? The extension works with raw pointers and 
fixed-size buffers, with bounds checking disabled for speed. Memory errors are 
therefore possible in four places:

- Loops over trajectory nodes, whose arrays are allocated for `num_trajectory_steps + 1` nodes.
- The boundary between Python and C: shapes, dtypes and memory layout of arrays 
  passed by the caller.
- Numerical code (Cholesky solver, scaling loop) fed with degenerate values.
- Ownership of the arrays returned to Python.

Why these specific 5 tests? They cover all four places without redundancy, 
ensuring the following core guarantees:

1. RANDOM INPUT FUZZING (test_random_inputs_fuzz)
   Guarantees: Thousands of random requests (reachable and unreachable targets,
   start poses on the position limits, symmetric and asymmetric limits, loose, 
   tight and extreme constraints, different node counts) finish with a valid 
   trajectory or with a documented `ValueError`, never with a crash, and every 
   returned trajectory is internally consistent.
   Why it's needed: Different inputs change the number of scaling iterations and the 
   size of every array. The test also verifies that enough requests pass inverse 
   kinematics, because targets rejected there never reach the dynamics code.

2. MINIMAL NODE COUNTS (test_minimal_node_counts)
   Guarantees: Trajectories with one, two and three steps (two to four nodes) 
   have the exact shapes and boundary conditions.
   Why it's needed: Off-by-one errors in loops over nodes appear first on the smallest arrays,
   where the first node is also the last one.

3. MALFORMED INPUT REJECTION (test_malformed_inputs_are_rejected)
   Guarantees: Arrays with a wrong shape, dtype or memory layout, non-finite 
   values, wrong argument types and invalid parameters are rejected with 
   `TypeError` or `ValueError` before any C code reads them.
   Why it's needed: The C code trusts the sizes of its input buffers, so the validation layer
   is the only protection against out-of-bounds reads.

4. EXTREME NUMERIC VALUES (test_extreme_numeric_values)
   Guarantees: Values from `1e-12` to `1e300` in limits, durations, masses, inertias, 
   geometry and solver parameters never crash the planner, and any returned trajectory
   contains only finite numbers.
   Why it's needed: Degenerate numbers push the solver and the scaling loop into rarely
   used branches (pivot replacement, overflow guards, early exits).

5. OWNERSHIP OF RETURNED ARRAYS (test_returned_arrays_own_their_memory)
   Guarantees: Returned arrays do not share memory with the inputs or with each other, 
   stay valid after the inputs are modified or freed, and repeated calls neither 
   change earlier results nor accumulate state.
   Why it's needed: A returned view of a freed buffer is a use-after-free that
   appears only later, when the allocator reuses the memory.

The optional command line argument sets the number of fuzzing iterations 
(`python tests/test_asan_fuzz.py 500`). The random seed is fixed, so every failure is 
reproducible. Unlike TSan, ASan does not depend on the number of OpenMP threads.
"""

import gc
import sys
import random
import numpy as np
from trajectory_planning import plan_trajectory

# ==================================================================================================

SEED = 22122026
NUM_FUZZ_ITERATIONS = 10_000
MIN_DYNAMICS_REACH_RATIO = 0.3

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
    most requests pass inverse kinematics and reach the dynamics code.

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
    
    # Push initial positions to the extreme limits to stress boundary array accesses
    initial_joint_positions = np.array(
        [rng.choice([-3.14, 3.14, rng.uniform(-3.0, 3.0)]) for _ in range(num_joints)], 
        dtype=np.float64
    )
    
    if rng.random() < 0.8:
        # Reachable target: pose of a random configuration, so that the dynamics code is reached
        goal = np.array([rng.uniform(-3.0, 3.0) for _ in range(num_joints)], dtype=np.float64)
        target_pose = forward_kinematics(goal, base_params["dh_parameters"])
    else:
        # Arbitrary target near or outside the workspace boundary
        target_pose = np.eye(4, dtype=np.float64)
        target_pose[0, 3] = rng.uniform(0.1, 0.9)
        target_pose[1, 3] = rng.uniform(-0.6, 0.6)
        target_pose[2, 3] = rng.uniform(0.1, 0.9)
    
    # Aggressively randomize constraints to force the scaling algorithm 
    # to allocate and access arrays under stress conditions
    extreme = rng.random() < 0.1
    
    def pick(values: list) -> float:
        return 10.0 ** rng.uniform(-3.0, 6.0) if extreme else rng.choice(values)
    
    constraints = np.zeros((num_joints, 8), dtype=np.float64)
    
    for j in range(num_joints):
        tau = 150.0 if j < 3 else 28.0
        constraints[j] = [
            -3.14, 3.14,
            -pick([0.05, 0.5, 3.0]), pick([0.05, 0.5, 3.0]),
            -pick([0.1, 1.0, 10.0]), pick([0.1, 1.0, 10.0]),
            -tau * rng.choice([0.5, 1.0]), tau * rng.choice([0.5, 1.0]),
        ]
    
    duration = 10.0 ** rng.uniform(-3.0, 4.0) if extreme else rng.uniform(0.1, 10.0)
    
    return {
        "initial_joint_positions": initial_joint_positions,
        "target_pose": target_pose,
        "dh_parameters": base_params["dh_parameters"],
        "constraints": constraints,
        "masses": base_params["masses"],
        "centers_of_mass": base_params["centers_of_mass"],
        "inertia_tensors": base_params["inertia_tensors"],
        "gravity": base_params["gravity"],
        "trajectory_duration": duration,
        "num_trajectory_steps": rng.choice([1, 2, 3, rng.randint(4, 500)]),
        "ik_max_iterations": rng.choice([10, 50, 100, 500]),
        "ik_tolerance": 1e-6,
        "ik_damping": rng.uniform(0.01, 0.5),
        "max_scaling_iterations": rng.choice([5, 20, 50]),
        "scaling_safety_margin": rng.uniform(1.01, 1.5),
    }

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
    assert result.velocities.shape == (expected_nodes, 6), "Velocities have a wrong shape"
    assert result.accelerations.shape == (expected_nodes, 6), "Accelerations have a wrong shape"
    assert result.torques.shape == (expected_nodes, 6), "Torques have a wrong shape"
    
    assert np.array_equal(result.positions[0], inputs["initial_joint_positions"]), "Wrong start"
    assert np.all(result.velocities[[0, -1]] == 0.0), "Boundary velocities must be zero"
    assert np.allclose(result.accelerations[[0, -1]], 0.0, atol=1e-9), "Boundary accelerations must be zero"
    
    # Every element must be written, so no array may keep a NaN or an uninitialized value.
    for name in ("time", "positions", "velocities", "accelerations", "torques"):
        assert np.all(np.isfinite(getattr(result, name))), f"Non-finite values in {name}"
    
    for values, lo, hi in (
        (result.velocities, 2, 3),
        (result.accelerations, 4, 5),
        (result.torques, 6, 7),
    ):
        assert np.all(values <= constraints[:, hi] * (1.0 + 1e-6) + 1e-9), "Upper limit exceeded"
        assert np.all(values >= constraints[:, lo] * (1.0 + 1e-6) - 1e-9), "Lower limit exceeded"

# ==================================================================================================

def test_random_inputs_fuzz(num_iterations: int = NUM_FUZZ_ITERATIONS):
    rng = random.Random(SEED)
    counts = {"ok": 0, "ik": 0, "scaling": 0, "infeasible": 0}
    
    print(f"Starting ASan fuzz test for {num_iterations} iterations (seed {SEED})...")
    print("If ASan detects a memory error, the process will abort immediately.\n")
    
    for i in range(num_iterations):
        inputs = generate_random_inputs(rng)
        
        try:
            result = plan_trajectory(**inputs)
        except ValueError as e:
            # Expected logical failures are fine, but they must be documented ones. ASan would
            # have aborted before reaching this block if there was a memory corruption.
            counts[classify_error(str(e))] += 1
        except Exception as e:
            raise AssertionError(f"Iteration {i+1}: unexpected {type(e).__name__} - {e}")
        else:
            counts["ok"] += 1
            # Verify memory was written correctly (catches silent corruption)
            assert_trajectory_is_consistent(inputs, result)
        
        # Progress indicator
        if (i + 1) % 100 == 0:
            print(f"Completed {i + 1}/{num_iterations} iterations safely.")
    
    print(f"\nOutcomes: {counts}")
    
    # Requests rejected by inverse kinematics never reach the dynamics code.
    reached = num_iterations - counts["ik"]
    assert reached >= MIN_DYNAMICS_REACH_RATIO * num_iterations, (
        f"Only {reached}/{num_iterations} requests reached the dynamics code"
    )
    assert counts["ok"] > 0, "No request produced a trajectory"

# ==================================================================================================

def test_minimal_node_counts():
    for num_steps in (1, 2, 3):
        inputs = get_fixed_valid_inputs(num_steps=num_steps)
        result = plan_trajectory(**inputs)
        
        assert_trajectory_is_consistent(inputs, result)
        assert result.time.shape == (num_steps + 1,), f"Wrong time grid for {num_steps} steps"

# ==================================================================================================

def test_malformed_inputs_are_rejected():
    base = get_fixed_valid_inputs(num_steps=50)
    
    cases = {
        "zero steps": lambda d: d.update(num_trajectory_steps=0),
        "negative steps": lambda d: d.update(num_trajectory_steps=-5),
        "float steps": lambda d: d.update(num_trajectory_steps=10.5),
        "zero ik iterations": lambda d: d.update(ik_max_iterations=0),
        "zero scaling iterations": lambda d: d.update(max_scaling_iterations=0),
        "zero duration": lambda d: d.update(trajectory_duration=0.0),
        "zero tolerance": lambda d: d.update(ik_tolerance=0.0),
        "fortran order constraints": lambda d: d.update(constraints=np.asfortranarray(d["constraints"])),
        "strided dh": lambda d: d.update(dh_parameters=np.repeat(d["dh_parameters"], 2, axis=0)[::2]),
        "transposed pose": lambda d: d.update(target_pose=np.ascontiguousarray(d["target_pose"]).T),
        "float32 masses": lambda d: d.update(masses=d["masses"].astype(np.float32)),
        "integer dh": lambda d: d.update(dh_parameters=d["dh_parameters"].astype(np.int64)),
        "five dh rows": lambda d: d.update(dh_parameters=d["dh_parameters"][:5].copy()),
        "seven dh rows": lambda d: d.update(dh_parameters=np.vstack([d["dh_parameters"]] * 2)[:7].copy()),
        "short initial positions": lambda d: d.update(initial_joint_positions=np.zeros(5)),
        "long initial positions": lambda d: d.update(initial_joint_positions=np.zeros(7)),
        "empty initial positions": lambda d: d.update(initial_joint_positions=np.zeros(0)),
        "small pose": lambda d: d.update(target_pose=np.eye(3)),
        "non rigid pose": lambda d: d["target_pose"].__setitem__((0, 0), 5.0),
        "bad last row of pose": lambda d: d["target_pose"].__setitem__((3, 3), 2.0),
        "nan in pose": lambda d: d["target_pose"].__setitem__((0, 3), np.nan),
        "inf in gravity": lambda d: d["gravity"].__setitem__(0, np.inf),
        "list instead of array": lambda d: d.update(masses=list(d["masses"])),
        "none instead of array": lambda d: d.update(gravity=None),
        "scalar instead of array": lambda d: d.update(gravity=np.float64(1.0)),
        "matrix instead of array": lambda d: d.update(masses=np.matrix(d["masses"])),
        "initial positions outside limits": lambda d: d["initial_joint_positions"].__setitem__(0, 4.0),
        "margin below one": lambda d: d.update(scaling_safety_margin=0.5),
        "torque bounds without zero": lambda d: d["constraints"].__setitem__((0, slice(6, 8)), [1.0, 2.0]),
    }
    
    for name, mutate in cases.items():
        inputs = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in base.items()}
        mutate(inputs)
        
        try:
            plan_trajectory(**inputs)
        except (TypeError, ValueError):
            continue
        raise AssertionError(f"Malformed input was accepted: {name}")

# ==================================================================================================

def test_extreme_numeric_values():
    def scale(key: str, factor: float):
        return lambda d: d.update({key: d[key] * factor})
    
    def set_limits(lo: int, hi: int, value: float):
        def mutate(d: dict):
            d["constraints"][:, lo] = -value
            d["constraints"][:, hi] = value
        return mutate
    
    cases = {}
    
    for value in (1e-12, 1e-6, 1e6, 1e12, 1e300):
        cases[f"velocity limits {value:g}"] = set_limits(2, 3, value)
        cases[f"acceleration limits {value:g}"] = set_limits(4, 5, value)
        cases[f"torque limits {value:g}"] = set_limits(6, 7, value)
    
    for value in (1e-9, 1e9, 1e300):
        cases[f"duration {value:g}"] = lambda d, v=value: d.update(trajectory_duration=v)
    
    for factor in (1e-12, 1e12):
        cases[f"masses x {factor:g}"] = scale("masses", factor)
        cases[f"inertias x {factor:g}"] = scale("inertia_tensors", factor)
        cases[f"gravity x {factor:g}"] = scale("gravity", factor)
        cases[f"dh lengths x {factor:g}"] = lambda d, f=factor: d.update(
            dh_parameters=d["dh_parameters"] * np.array([f, f, 1.0])
        )
        cases[f"target position {factor:g}"] = lambda d, f=factor: d["target_pose"].__setitem__((slice(0, 3), 3), f)
        cases[f"damping {factor:g}"] = lambda d, f=factor: d.update(ik_damping=f)
        cases[f"tolerance {factor:g}"] = lambda d, f=factor: d.update(ik_tolerance=f)
        cases[f"safety margin {factor:g}"] = lambda d, f=factor: d.update(scaling_safety_margin=max(1.0, f))
    
    cases["target at the base origin"] = lambda d: d["target_pose"].__setitem__((slice(0, 3), 3), 0.0)
    cases["stretched arm (singular)"] = lambda d: d["target_pose"].__setitem__((slice(0, 3), 3), [0.817, 0.109, 0.0])
    cases["start on every position limit"] = lambda d: d.update(initial_joint_positions=np.full(6, 3.14))
    
    for name, mutate in cases.items():
        inputs = get_fixed_valid_inputs(num_steps=50)
        mutate(inputs)
        
        try:
            result = plan_trajectory(**inputs)
        except ValueError as e:
            classify_error(str(e))
            continue
        except Exception as e:
            raise AssertionError(f"{name}: unexpected {type(e).__name__} - {e}")
        
        for field in ("time", "positions", "velocities", "accelerations", "torques"):
            assert np.all(np.isfinite(getattr(result, field))), f"{name}: non-finite values in {field}"

# ==================================================================================================

def test_returned_arrays_own_their_memory():
    inputs = get_fixed_valid_inputs(num_steps=200)
    result = plan_trajectory(**inputs)
    
    fields = ("time", "positions", "velocities", "accelerations", "torques")
    snapshot = {name: getattr(result, name).copy() for name in fields}
    
    # Returned arrays must not be views of the inputs or of each other.
    for name in fields:
        for key, value in inputs.items():
            if isinstance(value, np.ndarray):
                assert not np.shares_memory(getattr(result, name), value), f"{name} shares memory with {key}"
    
    for i, first in enumerate(fields):
        for second in fields[i + 1:]:
            assert not np.shares_memory(getattr(result, first), getattr(result, second)), (
                f"{first} shares memory with {second}"
            )
    
    # Destroy the inputs and churn the allocator, so that a dangling pointer would see new data.
    for value in inputs.values():
        if isinstance(value, np.ndarray):
            value.fill(np.nan)
    del inputs
    gc.collect()
    
    rng = random.Random(SEED)
    for _ in range(50):
        try:
            plan_trajectory(**generate_random_inputs(rng))
        except ValueError:
            pass
    
    for name in fields:
        assert np.array_equal(getattr(result, name), snapshot[name]), f"{name} was modified after the call"
    
    # Repeated calls must be independent of each other.
    first = plan_trajectory(**get_fixed_valid_inputs(num_steps=200))
    
    for i in range(200):
        again = plan_trajectory(**get_fixed_valid_inputs(num_steps=200))
        assert np.array_equal(first.torques, again.torques), f"Call {i+1} gives a different result"
        
        # Alternate with a failing request to exercise the error paths of the allocation code.
        failing = get_fixed_valid_inputs(num_steps=200)
        failing["constraints"][:, 6] = -0.001
        failing["constraints"][:, 7] = 0.001
        try:
            plan_trajectory(**failing)
            raise AssertionError("A request with impossible torque limits was accepted")
        except ValueError:
            pass

# ==================================================================================================

def run_all_tests(num_fuzz_iterations: int):
    tests = [
        ("test_random_inputs_fuzz", lambda: test_random_inputs_fuzz(num_fuzz_iterations)),
        ("test_minimal_node_counts", test_minimal_node_counts),
        ("test_malformed_inputs_are_rejected", test_malformed_inputs_are_rejected),
        ("test_extreme_numeric_values", test_extreme_numeric_values),
        ("test_returned_arrays_own_their_memory", test_returned_arrays_own_their_memory),
    ]
    
    passed = 0
    failed = 0
    
    print("Running ASan stress tests...\n" + "-" * 80)
    
    for name, test in tests:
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
    print("Finished. ASan aborts the process on a memory error, so a build with ASan reports none." if failed == 0 else "Check the failures above.")
    
    if failed > 0:
        sys.exit(1)

# ==================================================================================================

if __name__ == "__main__":
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else NUM_FUZZ_ITERATIONS
    run_all_tests(num_fuzz_iterations=iterations)

# ==================================================================================================
