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
# tests/test_fuzz_performance.py
# ==================================================================================================

"""
PERFORMANCE TESTING STRATEGY FOR TRAJECTORY PLANNING
====================================================

This benchmark suite represents the Minimal Sufficient Set of measurements required 
to describe the speed of the library to a user. Unlike the logical tests, it does not
decide whether the planner is correct. It measures how long a planning request takes,
and it checks only that the measured request really follows the intended path through 
the pipeline, because a fast crash or a fast failure is not a result.

Every benchmark prints a table to the console as soon as it finishes, together with a
description of the environment, so the numbers can be copied into the documentation.

Why these specific 3 benchmarks? They answer the three questions that a user asks 
before adopting the library, without redundancy:

1. LATENCY VS TRAJECTORY SIZE (test_latency_vs_trajectory_size)
   Answers: How long does one request take, and how does it grow with the number of steps?
   Method: The same valid request is repeated many times for several step counts.
   The table gives the median, the tail (P95, P99) and the maximum. A straight line fitted
   to the medians splits the cost into a fixed part and a part per trajectory node.
   Why it's needed: The median shows the typical speed, the tail shows whether the
   planner is predictable enough for a control loop, and the fit allows to estimate
   the time of any request size.

2. COST OF EACH PIPELINE OUTCOME (test_latency_by_scenario)
   Answers: What is the cost of the easy case, of the expensive case and of every failure?
   Method: Fixed requests that end in a trajectory without scaling, with scaling, or in
   one of the three documented errors. Every scenario asserts that it ends with the
   intended outcome.
   Why it's needed: It gives the best and the worst case. Failures must be fast,
   because a caller that tries many targets pays for every rejected one.

3. MIXED RANDOM WORKLOAD (test_mixed_random_workload)
   Answers: What is the throughput on a realistic stream of different requests, and how often
   does inverse kinematics fail on a target that is reachable?
   Method: Thousands of seeded random requests (reachable targets, loose and 
   tight limits, different step counts) are timed one by one, and the whole 
   run gives the overall throughput. Outcomes are grouped by category.
   Why it's needed: Single scenarios are chosen by hand, and a random stream does not 
   depend on that choice. The targets are poses of random configurations, so every
   inverse kinematics failure is a failure of the solver, not of the request.

HOW THE NUMBERS ARE MEASURED

- Requests are executed one after another from a single Python thread. Parallelism inside
  a request is provided by OpenMP and is part of the measured time.
- Only the call of `plan_trajectory` is timed, including input validation and the
  allocation of the result. Building the inputs is excluded.
- A few warm-up calls are discarded before every measurement.
- The garbage collector is disabled while timing, so collections do not add noise.
- Inputs are generated from a fixed seed, so every run measures the same requests.
- Times are reported as quantiles instead of the mean, because a single slow call, 
  for example one interrupted by the operating system, can distort an average.
- Configurations of one table are measured in turns, in blocks of calls, and not one 
  after another. A burst of system load then spreads over all rows instead of
  ruining one of them, which would make a larger request look faster than a smaller one.

HOW TO GET NUMBERS WORTH PUBLISHING

- Use the RELEASE BUILD, close other heavy programs and keep the laptop plugged in.
- Run the test several times and publish a typical run, together with the 
  environment block that the test prints.
- Medians are stable between runs. P95, P99 and the maximum depend on what else the
  machine does, so compare them only between runs made under the same conditions.
- The numbers describe one machine. They are not a comparison with another library.

    pixi run test-performance

Options: `--repeats N` (repetitions per latency measurement, defaults to `300`), 
`--iterations N` (requests of the mixed workload, defaults to `10000`).
"""

import gc
import os
import sys
import time
import random
import platform
import argparse
import numpy as np
from trajectory_planning import plan_trajectory

# ==================================================================================================

SEED = 22122026
NUM_WARMUP_CALLS = 20

# ==================================================================================================

def get_base_physical_parameters() -> dict:
    # Fixed physical parameters (UR5-like). 
    # These are NOT randomized to ensure physical validity and solver stability.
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

    The function is used only to build reachable targets, so that the benchmark
    measures successful planning and not just rejected requests.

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
    
    # Randomize initial joint positions within safe operational limits
    initial_joint_positions = np.array(
        [rng.uniform(-1.5, 1.5) for _ in range(num_joints)], 
        dtype=np.float64
    )
    
    # Target pose of a random configuration: reachable by construction, so that
    # most requests measure the full pipeline and not only an early rejection
    goal = np.array([rng.uniform(-1.5, 1.5) for _ in range(num_joints)], dtype=np.float64)
    target_pose = forward_kinematics(goal, base_params["dh_parameters"])
    
    # Randomize constraints: 50% chance of tight limits to intentionally trigger scaling
    is_tight = rng.choice([True, False])
    vel_max = 0.1 if is_tight else 2.0
    acc_max = 0.5 if is_tight else 5.0
    
    constraints = np.array([
        [-3.14, 3.14, -vel_max, vel_max, -acc_max, acc_max, -150.0, 150.0],
        [-3.14, 3.14, -vel_max, vel_max, -acc_max, acc_max, -150.0, 150.0],
        [-3.14, 3.14, -vel_max, vel_max, -acc_max, acc_max, -150.0, 150.0],
        [-3.14, 3.14, -vel_max, vel_max, -acc_max, acc_max, -28.0,  28.0],
        [-3.14, 3.14, -vel_max, vel_max, -acc_max, acc_max, -28.0,  28.0],
        [-3.14, 3.14, -vel_max, vel_max, -acc_max, acc_max, -28.0,  28.0],
    ], dtype=np.float64)
    
    return {
        "initial_joint_positions": initial_joint_positions,
        "target_pose": target_pose,
        "dh_parameters": base_params["dh_parameters"],
        "constraints": constraints,
        "masses": base_params["masses"],
        "centers_of_mass": base_params["centers_of_mass"],
        "inertia_tensors": base_params["inertia_tensors"],
        "gravity": base_params["gravity"],
        "trajectory_duration": rng.uniform(0.5, 5.0),
        "num_trajectory_steps": rng.randint(50, 200),
        "ik_max_iterations": 10_000,
        "ik_tolerance": 1e-6,
        "ik_damping": 0.2,
        "max_scaling_iterations": 20,
        "scaling_safety_margin": 1.1,
    }

# ==================================================================================================

def classify_outcome(message: str) -> str:
    """
    Map a `ValueError` message of `plan_trajectory` to an outcome category.

    Parameters
    ----------
    message : str
        Error message.

    Returns
    -------
    str
        One of `"IK_FAILURE"`, `"SCALING_FAILURE"`, `"INFEASIBLE"`.

    Raises
    ------
    AssertionError
        If the message is not a documented one.
    """
    if "Inverse kinematics failed" in message:
        return "IK_FAILURE"
    if "Kinodynamic scaling failed" in message:
        return "SCALING_FAILURE"
    if "infeasible at any duration" in message:
        return "INFEASIBLE"
    raise AssertionError(f"Unexpected ValueError: {message}")

# ==================================================================================================

def time_call(inputs: dict) -> tuple[float, str]:
    """
    Time one planning request.

    Parameters
    ----------
    inputs : dict
        Keyword arguments for `plan_trajectory`.

    Returns
    -------
    tuple[float, str]
        Elapsed time in milliseconds and the outcome category. A successful request 
        is checked for the expected number of nodes.

    Raises
    ------
    AssertionError
        If the call fails with anything other than a documented `ValueError`,
        or if a returned trajectory has a wrong size.
    """
    start = time.perf_counter_ns()
    
    try:
        result = plan_trajectory(**inputs)
    except ValueError as e:
        elapsed = (time.perf_counter_ns() - start) / 1e6
        return elapsed, classify_outcome(str(e))
    except Exception as e:
        raise AssertionError(f"Crash: {type(e).__name__} - {e}")
    
    elapsed = (time.perf_counter_ns() - start) / 1e6
    
    assert result.time.shape[0] == inputs["num_trajectory_steps"] + 1, "Wrong number of nodes"
    
    return elapsed, "SUCCESS"

# ==================================================================================================

def measure_interleaved(configs: dict, repeats: int, block: int = 10) -> dict:
    """
    Time several requests in turns.

    Calls of different configurations alternate in blocks, so that a burst of system load 
    affects all of them equally.

    Parameters
    ----------
    configs : dict
        Maps a name to a tuple `(inputs, expected)`, where `inputs` are the keyword
        arguments for `plan_trajectory` and `expected` is the outcome category 
        that every call must have.
    repeats : int
        Approximate number of timed calls per configuration.
    block : int
        Number of consecutive calls of one configuration. Defaults to `10`.

    Returns
    -------
    dict
        Maps every name to an array of elapsed times in milliseconds.
    """
    for inputs, _ in configs.values():
        for _ in range(NUM_WARMUP_CALLS):
            time_call(inputs)
    
    times = {name: [] for name in configs}
    
    gc.collect()
    gc.disable()
    try:
        for _ in range(max(1, repeats // block)):
            for name, (inputs, expected) in configs.items():
                for _ in range(block):
                    elapsed, outcome = time_call(inputs)
                    assert outcome == expected, f"{name}: expected {expected}, got {outcome}"
                    times[name].append(elapsed)
    finally:
        gc.enable()
    
    return {name: np.array(values) for name, values in times.items()}

# ==================================================================================================

def summarize(times: np.ndarray) -> dict:
    """
    Compute latency statistics.

    Parameters
    ----------
    times : np.ndarray
        Elapsed times in milliseconds.

    Returns
    -------
    dict
        Keys `count`, `min`, `median`, `p95`, `p99`, `max`.
    """
    return {
        "count": int(times.size),
        "min": float(np.min(times)),
        "median": float(np.median(times)),
        "p95": float(np.percentile(times, 95)),
        "p99": float(np.percentile(times, 99)),
        "max": float(np.max(times)),
    }

# ==================================================================================================

def format_table(headers: list, rows: list) -> str:
    """
    Format rows as an aligned console table.

    The first column is left-aligned and all the others are right-aligned.

    Parameters
    ----------
    headers : list
        Column titles.
    rows : list
        Table rows. Every cell is converted with `str`.

    Returns
    -------
    str
        Table drawn with box characters.
    """
    cells = [[str(c) for c in row] for row in rows]
    widths = [max(len(str(h)), *(len(r[i]) for r in cells)) for i, h in enumerate(headers)]
    
    def line(values: list) -> str:
        parts = [v.ljust(w) if i == 0 else v.rjust(w) for i, (v, w) in enumerate(zip(values, widths))]
        return "│ " + " │ ".join(parts) + " │"
    
    def rule(left: str, middle: str, right: str) -> str:
        return left + middle.join("─" * (w + 2) for w in widths) + right
    
    lines = [rule("┌", "┬", "┐"), line([str(h) for h in headers]), rule("├", "┼", "┤")]
    lines += [line(r) for r in cells]
    lines.append(rule("└", "┴", "┘"))
    
    return "\n".join(lines)

# ==================================================================================================

def get_cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()

def get_environment() -> dict:
    return {
        "CPU": get_cpu_model(),
        "Logical cores": os.cpu_count(),
        "OS": platform.platform(),
        "Python": platform.python_version(),
        "NumPy": np.__version__,
    }

# ==================================================================================================

def test_latency_vs_trajectory_size(repeats: int = 300) -> tuple[str, str]:
    sizes = (50, 100, 200, 500, 1000, 5000, 20000)
    
    configs = {n: (get_fixed_valid_inputs(n), "SUCCESS") for n in sizes}
    times = measure_interleaved(configs, repeats)
    
    rows = []
    medians = []
    
    for n in sizes:
        s = summarize(times[n])
        medians.append(s["median"])
        rows.append([f"{n:,}", f"{s['median']:.3f}", f"{s['p95']:.3f}", f"{s['p99']:.3f}", f"{s['max']:.3f}"])
    
    # Straight line through the medians: time = fixed + per_node * nodes.
    nodes = np.array(sizes) + 1.0
    per_node, fixed = np.polyfit(nodes, medians, 1)
    predicted = fixed + per_node * nodes
    r_squared = 1.0 - np.sum((medians - predicted) ** 2) / np.sum((medians - np.mean(medians)) ** 2)
    
    assert per_node > 0.0, "Time must grow with the number of nodes"
    
    text = format_table(["Steps", "Median, ms", "P95, ms", "P99, ms", "Max, ms"], rows)
    text += (
        f"\n\nLinear fit of the medians: {fixed:.3f} ms fixed cost + {per_node * 1000:.3f} µs per node"
        f" (R² = {r_squared:.3f})."
    )
    
    return "Latency vs. trajectory size", text

# ==================================================================================================

def test_latency_by_scenario(repeats: int = 300) -> tuple[str, str]:
    configs = {}
    
    easy = get_fixed_valid_inputs(200)
    configs["Success, no scaling needed"] = (easy, "SUCCESS")
    
    scaled = get_fixed_valid_inputs(200)
    scaled["constraints"][1, 6:8] = [-100.0, 100.0]
    configs["Success, torque limit forces scaling"] = (scaled, "SUCCESS")
    
    tight = get_fixed_valid_inputs(200)
    tight["constraints"][1, 6:8] = [-98.0, 98.0]
    configs["Success, tighter torque limit"] = (tight, "SUCCESS")
    
    scaling_fail = get_fixed_valid_inputs(200)
    scaling_fail["constraints"][1, 6:8] = [-100.0, 100.0]
    scaling_fail["max_scaling_iterations"] = 1
    configs["Failure: scaling did not converge"] = (scaling_fail, "SCALING_FAILURE")
    
    static = get_fixed_valid_inputs(200)
    static["constraints"][:, 6:8] = [-0.001, 0.001]
    configs["Failure: infeasible at any duration"] = (static, "INFEASIBLE")
    
    unreachable = get_fixed_valid_inputs(200)
    unreachable["target_pose"][0, 3] = 10.0
    configs["Failure: unreachable target (800 IK iterations)"] = (unreachable, "IK_FAILURE")
    
    times = measure_interleaved(configs, repeats)
    
    rows = []
    for name in configs:
        s = summarize(times[name])
        rows.append([name, f"{s['median']:.3f}", f"{s['p95']:.3f}", f"{s['p99']:.3f}", f"{s['max']:.3f}"])
    
    return (
        "Latency by pipeline outcome (200 steps)",
        format_table(["Scenario", "Median, ms", "P95, ms", "P99, ms", "Max, ms"], rows),
    )

# ==================================================================================================

def test_mixed_random_workload(iterations: int = 10_000) -> tuple[str, str]:
    rng = random.Random(SEED)
    
    # Inputs are built before timing, so only the planner is measured.
    all_inputs = [generate_random_inputs(rng) for _ in range(iterations)]
    
    for inputs in all_inputs[:NUM_WARMUP_CALLS]:
        time_call(inputs)
    
    results = {}
    
    gc.collect()
    gc.disable()
    try:
        wall_start = time.perf_counter()
        for inputs in all_inputs:
            elapsed, category = time_call(inputs)
            results.setdefault(category, []).append(elapsed)
        wall_time = time.perf_counter() - wall_start
    finally:
        gc.enable()
    
    assert "SUCCESS" in results, "No request of the workload produced a trajectory"
    
    rows = []
    
    for category in ("SUCCESS", "SCALING_FAILURE", "INFEASIBLE", "IK_FAILURE"):
        if category not in results:
            continue
        times = np.array(results[category])
        s = summarize(times)
        rows.append([
            category, f"{times.size:,} ({100.0 * times.size / iterations:.1f}%)", f"{s['median']:.3f}", 
            f"{s['p95']:.3f}", f"{s['p99']:.3f}", f"{s['max']:.3f}",
        ])
    
    everything = np.concatenate([np.array(v) for v in results.values()])
    s = summarize(everything)
    rows.append([
        "ALL", f"{iterations:,}", f"{s['median']:.3f}", f"{s['p95']:.3f}", f"{s['p99']:.3f}", f"{s['max']:.3f}"
    ])
    
    # Targets are poses of random configurations, so they are reachable by construction.
    ik_failures = len(results.get("IK_FAILURE", []))
    ik_success_rate = 100.0 * (iterations - ik_failures) / iterations
    
    text = format_table(["Outcome", "Requests", "Median, ms", "P95, ms", "P99, ms", "Max, ms"], rows)
    text += f"\n\nInverse kinematics solved {ik_success_rate:.1f}% of the targets, all of which are reachable."
    text += f"\nOverall throughput (requests run one after another): {iterations / wall_time:,.0f} plans/s ({iterations:,} requests in {wall_time:.2f} s)."
    
    return f"Mixed random workload ({iterations:,} requests)", text

# ==================================================================================================

def print_section(title: str, body: str) -> None:
    print("\n" + title)
    print("=" * len(title))
    print(body)

# ==================================================================================================

def run_all_tests(repeats: int, iterations: int):
    tests = [
        ("test_latency_vs_trajectory_size", lambda: test_latency_vs_trajectory_size(repeats)),
        ("test_latency_by_scenario", lambda: test_latency_by_scenario(repeats)),
        ("test_mixed_random_workload", lambda: test_mixed_random_workload(iterations)),
    ]
    
    passed = 0
    failed = 0
    
    print("=" * 80)
    print("PERFORMANCE TESTS")
    print("=" * 80)
    
    print_section("Environment", "\n".join(f"{k:<14}: {v}" for k, v in get_environment().items()))
    
    for name, test in tests:
        try:
            title, body = test()
            print_section(title, body)
            print(f"\n[PASS] {name}")
            passed += 1
        except AssertionError as e:
            print(f"\n[FAIL] {name}: {e}")
            failed += 1
        except Exception as e:
            print(f"\n[ERROR] {name}: Unexpected {type(e).__name__} - {e}")
            failed += 1
    
    print("\n" + "-" * 80)
    print(f"Results: {passed} passed, {failed} failed")
    
    # Exit with error code if anything failed, making it CI/CD friendly
    if failed > 0:
        sys.exit(1)

# ==================================================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Performance tests of trajectory_planning.")
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--iterations", type=int, default=10_000)
    args = parser.parse_args()
    
    run_all_tests(args.repeats, args.iterations)

# ==================================================================================================
