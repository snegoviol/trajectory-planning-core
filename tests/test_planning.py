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
# tests/test_planning.py
# ==================================================================================================

"""
LOGICAL TESTING STRATEGY FOR TRAJECTORY PLANNING
================================================

This test suite represents the Minimal Sufficient Set of logical tests required 
to validate the control flow of the `plan_trajectory` pipeline: input validation, 
inverse kinematics, kinodynamic time scaling and the contract of every failure 
mode. Unlike performance tests, these tests verify that the planner either returns 
a trajectory that respects all declared limits, or fails loudly with the error that 
describes the actual cause.

Why these specific 12 tests? They cover the complete lifecycle of a planning 
request without redundancy, ensuring the following core guarantees:

1. SUCCESS PATH (test_valid_input_returns_trajectory)
   Guarantees: A valid request returns a `Trajectory` with consistent shapes, a 
   positive duration, and velocities, accelerations and torques inside their limits.
   Why it's needed: If the baseline is wrong, all subsequent tests are invalid.

2. INVERSE KINEMATICS FAILURE (test_invalid_input_fails_at_inverse_kinematics)
   Guarantees: An unreachable target is reported as an IK convergence error and 
   never reaches the dynamics stage.
   Why it's needed: Distinguishes a geometric failure from a dynamic one.

3. VELOCITY BOUND ON DURATION (test_tight_velocity_limits_extend_duration)
   Guarantees: Tight velocity limits stretch the duration to at least the closed-form
   bound `15 / 8 * |dq| / limit` of the quintic profile, instead of failing.
   Why it's needed: Velocity and acceleration limits are resolved analytically before
   the scaling loop, and this bound is the exact minimal duration.

4. SIGN-AWARE LIMITS (test_asymmetric_velocity_limits_are_sign_aware)
   Guarantees: Lower and upper limits are applied to values of the matching sign.
   Why it's needed: Comparing against `max(|min|, |max|)` silently allows motion 
   beyond the stricter bound.

5. SCALING CONVERGENCE (test_kinodynamic_scaling_converges_with_enough_iterations)
   Guarantees: When a torque limit is violated, the duration is stretched until the 
   limit holds.
   Why it's needed: Proves that the time scaling loop actually resolves violations.

6. SCALING ITERATION LIMIT (test_invalid_input_fails_at_kinodynamic_scaling_iterations)
   Guarantees: With too few iterations the planner reports a scaling convergence 
   error (status `1`) instead of returning an infeasible trajectory.
   Why it's needed: A trajectory that violates limits must never be returned silently.

7. STATIC TORQUE INFEASIBILITY (test_invalid_input_fails_at_static_torque)
   Guarantees: If a gravitational torque at an endpoint exceeds its limit, the planner 
   reports that the trajectory is infeasible at any duration (status `2`).
   Why it's needed: No duration can fix this case, so waiting for the iteration limit
   would waste time and give a misleading error.

8. ZERO VELOCITY LIMIT (test_invalid_input_fails_at_zero_velocity_limit)
   Guarantees: Motion in a direction whose velocity limit is zero is reported as 
   infeasible at any duration (status `2`).
   Why it's needed: The required duration would be infinite.

9. ZERO ACCELERATION LIMIT (test_invalid_input_fails_at_zero_acceleration_limit)
   Guarantees: A zero acceleration limit is reported in the same way as in test 8.
   Why it's needed: The quintic profile accelerates in both directions, so either 
   bound can make the motion impossible.

10. INITIAL POSITION VALIDATION (test_invalid_input_fails_at_initial_position_outside_limits)
   Guarantees: A start configuration outside the position limits is rejected.
   Why it's needed: Time scaling cannot repair a position violation, so it must be 
   rejected before planning.

11. TORQUE BOUNDS VALIDATION (test_invalid_input_fails_at_torque_bounds_without_zero)
   Guarantees: Torque bounds that exclude `0.0` are rejected.
   Why it's needed: The robot at rest would always violate such limits, and the 
   sign-aware check would treat them incorrectly.

12. SAFETY MARGIN VALIDATION (test_invalid_input_fails_at_safety_margin_below_one)
   Guarantees: A `scaling_safety_margin` below `1.0` is rejected.
   Why it's needed: A margin below one shrinks the duration after scaling and can 
   prevent convergence.

Scope: these tests verify planner logic and failure contracts. They do not compare 
the computed torques with an independent dynamics reference, so the numerical 
correctness of the inverse dynamics must be validated separately.
"""

import sys
import numpy as np
from trajectory_planning import plan_trajectory, Trajectory

# ==================================================================================================

def get_valid_inputs() -> dict:
    num_joints = 6
    
    initial_joint_positions = np.zeros(num_joints, dtype=np.float64)
    
    target_pose = np.eye(4, dtype=np.float64)
    target_pose[0, 3] = 0.4
    target_pose[1, 3] = 0.3
    target_pose[2, 3] = 0.6
    
    dh_parameters = np.array([
        [0.0,     0.089,  np.pi/2],
        [-0.425,  0.0,    0.0],
        [-0.392,  0.0,    0.0],
        [0.0,     0.109,  np.pi/2],
        [0.0,     0.095, -np.pi/2],
        [0.0,     0.082,  0.0],
    ], dtype=np.float64)
    
    constraints = np.array([
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -180.0, 180.0],
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -180.0, 180.0],
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -180.0, 180.0],
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -28.0,  28.0],
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -28.0,  28.0],
        [-3.14, 3.14, -2.0, 2.0, -5.0, 5.0, -28.0,  28.0],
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
        "initial_joint_positions": initial_joint_positions,
        "target_pose": target_pose,
        "dh_parameters": dh_parameters,
        "constraints": constraints,
        "masses": masses,
        "centers_of_mass": centers_of_mass,
        "inertia_tensors": inertia_tensors,
        "gravity": gravity,
        "trajectory_duration": 2.0,
        "num_trajectory_steps": 100,
        "ik_max_iterations": 800,
        "ik_tolerance": 1e-6,
        "ik_damping": 0.1,
        "max_scaling_iterations": 80,
        "scaling_safety_margin": 1.1,
    }

# ==================================================================================================

def assert_raises_value_error(inputs: dict, expected_message: str) -> None:
    """
    Assert that planning raises `ValueError` containing `expected_message`.

    Parameters
    ----------
    inputs : dict
        Keyword arguments for `plan_trajectory`.
    expected_message : str
        Substring that must be present in the error message.

    Raises
    ------
    AssertionError
        If no `ValueError` is raised or its message does not match.
    """
    try:
        plan_trajectory(**inputs)
    except ValueError as e:
        error_msg = str(e)
        assert expected_message in error_msg, f"Wrong error message: {error_msg}"
        return
    raise AssertionError(f"Expected ValueError was not raised: {expected_message!r}")

# ==================================================================================================

def assert_within_limits(result: Trajectory, constraints: np.ndarray, rel_tol: float = 1e-6) -> None:
    """
    Assert that velocities, accelerations and torques respect their limits.

    Parameters
    ----------
    result : Trajectory
        Planned trajectory.
    constraints : np.ndarray
        Joint limits of shape `(6, 8)`.
    rel_tol : float
        Relative tolerance applied to every limit. Defaults to `1e-6`.

    Raises
    ------
    AssertionError
        If any value is outside its limits.
    """
    for name, values, lo, hi in (
        ("velocities", result.velocities, 2, 3),
        ("accelerations", result.accelerations, 4, 5),
        ("torques", result.torques, 6, 7),
    ):
        upper = constraints[:, hi] * (1.0 + rel_tol) + 1e-9
        lower = constraints[:, lo] * (1.0 + rel_tol) - 1e-9
        assert np.all(values <= upper), f"{name} exceed the upper limits"
        assert np.all(values >= lower), f"{name} exceed the lower limits"

# ==================================================================================================

def test_valid_input_returns_trajectory():
    inputs = get_valid_inputs()
    result = plan_trajectory(**inputs)
    
    assert isinstance(result, Trajectory), "Result is not a Trajectory instance"
    
    expected_nodes = inputs["num_trajectory_steps"] + 1
    
    assert result.time.shape == (expected_nodes,), f"Time shape mismatch: {result.time.shape}"
    assert result.positions.shape == (expected_nodes, 6), f"Positions shape mismatch: {result.positions.shape}"
    assert result.velocities.shape == (expected_nodes, 6), f"Velocities shape mismatch: {result.velocities.shape}"
    assert result.accelerations.shape == (expected_nodes, 6), f"Accelerations shape mismatch: {result.accelerations.shape}"
    assert result.torques.shape == (expected_nodes, 6), f"Torques shape mismatch: {result.torques.shape}"
    
    assert result.time[-1] > 0.0, "Final time must be positive"
    assert_within_limits(result, inputs["constraints"])

# ==================================================================================================

def test_invalid_input_fails_at_inverse_kinematics():
    inputs = get_valid_inputs()
    
    inputs["target_pose"][0, 3] = 10.0
    inputs["ik_max_iterations"] = 5
    
    assert_raises_value_error(inputs, "Inverse kinematics failed to converge")

# ==================================================================================================

def test_tight_velocity_limits_extend_duration():
    inputs = get_valid_inputs()
    reference = plan_trajectory(**inputs)
    max_delta = np.max(np.abs(reference.positions[-1] - reference.positions[0]))
    
    limit = 0.01
    inputs["constraints"][:, 2] = -limit
    inputs["constraints"][:, 3] = limit
    result = plan_trajectory(**inputs)
    
    # Peak of the quintic velocity profile is 15 / 8 of the mean velocity.
    min_duration = 1.875 * max_delta / limit
    
    assert result.time[-1] >= min_duration * (1.0 - 1e-9), "Duration is shorter than the velocity bound"
    assert_within_limits(result, inputs["constraints"])

# ==================================================================================================

def test_asymmetric_velocity_limits_are_sign_aware():
    inputs = get_valid_inputs()
    inputs["constraints"][:, 2] = -0.5
    inputs["constraints"][:, 3] = 2.0
    
    result = plan_trajectory(**inputs)
    
    assert_within_limits(result, inputs["constraints"])
    assert np.min(result.velocities) < -0.4, "Negative motion must use the lower limit"

# ==================================================================================================

def test_kinodynamic_scaling_converges_with_enough_iterations():
    inputs = get_valid_inputs()
    inputs["constraints"][1, 6] = -100.0
    inputs["constraints"][1, 7] = 100.0
    
    reference = plan_trajectory(**get_valid_inputs())
    result = plan_trajectory(**inputs)
    
    assert result.time[-1] > reference.time[-1], "Torque limit must stretch the duration"
    assert_within_limits(result, inputs["constraints"])

# ==================================================================================================

def test_invalid_input_fails_at_kinodynamic_scaling_iterations():
    inputs = get_valid_inputs()
    
    # The static torque of joint 2 is below 100, but the dynamic part pushes the peak above it.
    inputs["constraints"][1, 6] = -100.0
    inputs["constraints"][1, 7] = 100.0
    inputs["max_scaling_iterations"] = 1
    
    assert_raises_value_error(inputs, "Kinodynamic scaling failed to converge")

# ==================================================================================================

def test_invalid_input_fails_at_static_torque():
    inputs = get_valid_inputs()
    
    # Endpoint torques are purely gravitational, so no duration can satisfy such limits.
    inputs["constraints"][:, 6] = -0.001
    inputs["constraints"][:, 7] = 0.001
    
    assert_raises_value_error(inputs, "infeasible at any duration")

# ==================================================================================================

def test_invalid_input_fails_at_zero_velocity_limit():
    inputs = get_valid_inputs()
    reference = plan_trajectory(**inputs)
    
    moving_joint = int(np.argmax(reference.positions[-1] - reference.positions[0]))
    assert reference.positions[-1, moving_joint] > 0.0, "Test requires a joint moving forward"
    
    inputs["constraints"][moving_joint, 3] = 0.0
    
    assert_raises_value_error(inputs, "infeasible at any duration")

# ==================================================================================================

def test_invalid_input_fails_at_zero_acceleration_limit():
    inputs = get_valid_inputs()
    inputs["constraints"][0, 5] = 0.0
    
    assert_raises_value_error(inputs, "infeasible at any duration")

# ==================================================================================================

def test_invalid_input_fails_at_initial_position_outside_limits():
    inputs = get_valid_inputs()
    inputs["initial_joint_positions"][0] = 4.0
    
    assert_raises_value_error(inputs, "within position limits")

# ==================================================================================================

def test_invalid_input_fails_at_torque_bounds_without_zero():
    inputs = get_valid_inputs()
    inputs["constraints"][0, 6] = 1.0
    inputs["constraints"][0, 7] = 10.0
    
    assert_raises_value_error(inputs, "torque bounds to include 0.0")

# ==================================================================================================

def test_invalid_input_fails_at_safety_margin_below_one():
    inputs = get_valid_inputs()
    inputs["scaling_safety_margin"] = 0.9
    
    assert_raises_value_error(inputs, ">= 1.0")

# ==================================================================================================

def run_all_tests():
    tests = [
        test_valid_input_returns_trajectory,
        test_invalid_input_fails_at_inverse_kinematics,
        test_tight_velocity_limits_extend_duration,
        test_asymmetric_velocity_limits_are_sign_aware,
        test_kinodynamic_scaling_converges_with_enough_iterations,
        test_invalid_input_fails_at_kinodynamic_scaling_iterations,
        test_invalid_input_fails_at_static_torque,
        test_invalid_input_fails_at_zero_velocity_limit,
        test_invalid_input_fails_at_zero_acceleration_limit,
        test_invalid_input_fails_at_initial_position_outside_limits,
        test_invalid_input_fails_at_torque_bounds_without_zero,
        test_invalid_input_fails_at_safety_margin_below_one,
    ]
    
    passed = 0
    failed = 0
    
    print("Running tests...\n" + "-" * 80)
    
    for test in tests:
        try:
            test()
            print(f"[PASS] {test.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"[FAIL] {test.__name__}: {e}")
            failed += 1
        except Exception as e:
            print(f"[ERROR] {test.__name__}: Unexpected {type(e).__name__} - {e}")
            failed += 1
            
    print("-" * 80)
    print(f"Results: {passed} passed, {failed} failed")
    
    if failed > 0:
        sys.exit(1)

# ==================================================================================================

if __name__ == "__main__":
    run_all_tests()

# ==================================================================================================
