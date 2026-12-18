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

# ==================================================================================================

def test_invalid_input_fails_at_inverse_kinematics():
    inputs = get_valid_inputs()
    
    inputs["target_pose"][0, 3] = 10.0
    inputs["ik_max_iterations"] = 5
    
    try:
        plan_trajectory(**inputs)
        raise AssertionError("Expected ValueError was not raised for unreachable target")
    except ValueError as e:
        error_msg = str(e)
        assert "Inverse kinematics failed to converge" in error_msg, f"Wrong error message: {error_msg}"

# ==================================================================================================

def test_invalid_input_fails_at_kinodynamic_scaling():
    inputs = get_valid_inputs()
    
    inputs["constraints"][:, 3] = 0.001
    inputs["constraints"][:, 5] = 0.001
    inputs["max_scaling_iterations"] = 2
    
    try:
        plan_trajectory(**inputs)
        raise AssertionError("Expected ValueError was not raised for tight constraints")
    except ValueError as e:
        error_msg = str(e)
        assert "Kinodynamic scaling failed to converge" in error_msg, f"Wrong error message: {error_msg}"

# ==================================================================================================

def run_all_tests():
    tests = [
        test_valid_input_returns_trajectory,
        test_invalid_input_fails_at_inverse_kinematics,
        test_invalid_input_fails_at_kinodynamic_scaling,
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
