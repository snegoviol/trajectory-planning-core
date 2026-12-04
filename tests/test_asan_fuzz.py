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

import sys
import random
import numpy as np
from trajectory_planning import plan_trajectory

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

def generate_random_inputs() -> dict:
    num_joints = 6
    base_params = get_base_physical_parameters()
    
    # Push initial positions to extreme limits to stress boundary array accesses
    initial_joint_positions = np.array(
        [random.uniform(-3.0, 3.0) for _ in range(num_joints)], 
        dtype=np.float64
    )
    
    # Generate targets near or outside singularity boundaries
    target_pose = np.eye(4, dtype=np.float64)
    target_pose[0, 3] = random.uniform(0.1, 0.9)
    target_pose[1, 3] = random.uniform(-0.6, 0.6)
    target_pose[2, 3] = random.uniform(0.1, 0.9)
    
    # Aggressively randomize constraints to force the scaling algorithm 
    # to allocate and access arrays under stress conditions
    is_tight = random.choice([True, False])
    vel_max = 0.05 if is_tight else 3.0
    acc_max = 0.1 if is_tight else 10.0
    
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
        "trajectory_duration": random.uniform(0.1, 10.0),
        "num_trajectory_steps": random.randint(10, 500),
        "ik_max_iterations": random.choice([10, 50, 100]),
        "ik_tolerance": 1e-6,
        "ik_damping": random.uniform(0.01, 0.5),
        "max_scaling_iterations": random.choice([5, 20, 50]),
        "scaling_safety_margin": random.uniform(1.01, 1.5),
    }

# ==================================================================================================

def run_asan_fuzz_test(num_iterations: int) -> None:
    print(f"Starting ASan fuzz test for {num_iterations} iterations...")
    print("If ASan detects a memory error, the process will abort immediately.\n")
    
    for i in range(num_iterations):
        inputs = generate_random_inputs()
        
        try:
            result = plan_trajectory(**inputs)
            
            # Verify memory was written correctly (catches silent corruption)
            expected_nodes = inputs["num_trajectory_steps"] + 1
            assert result.time.shape[0] == expected_nodes
            
        except ValueError:
            # Expected logical failures are fine. ASan would have aborted before 
            # reaching this except block if there was a memory corruption.
            pass
        except Exception as e:
            print(f"\n[UNEXPECTED CRASH] Iteration {i+1}: {type(e).__name__} - {e}")
            sys.exit(1)
        
        # Progress indicator
        if (i + 1) % 100 == 0:
            print(f"Completed {i + 1}/{num_iterations} iterations safely.")
    
    print("\n[SUCCESS] All iterations completed. No ASan errors detected.")

# ==================================================================================================

if __name__ == "__main__":
    run_asan_fuzz_test(num_iterations=10_000)

# ==================================================================================================
