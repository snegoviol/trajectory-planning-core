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

import sys
import time
import random
import numpy as np
from trajectory_planning import plan_trajectory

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

def generate_random_inputs() -> dict:
    num_joints = 6
    base_params = get_base_physical_parameters()
    
    # Randomize initial joint positions within safe operational limits
    initial_joint_positions = np.array(
        [random.uniform(-1.5, 1.5) for _ in range(num_joints)], 
        dtype=np.float64
    )
    
    # Randomize target pose translation within a reachable workspace envelope
    # Rotation is kept as identity to avoid generating invalid SE(3) matrices
    target_pose = np.eye(4, dtype=np.float64)
    target_pose[0, 3] = random.uniform(0.2, 0.8)   # X: 20cm to 80cm
    target_pose[1, 3] = random.uniform(-0.5, 0.5)  # Y: -50cm to 50cm
    target_pose[2, 3] = random.uniform(0.2, 0.8)   # Z: 20cm to 80cm
    
    # Randomize constraints: 50% chance of tight limits to intentionally trigger scaling failures
    is_tight = random.choice([True, False])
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
        "trajectory_duration": random.uniform(0.5, 5.0),
        "num_trajectory_steps": random.randint(50, 200),
        "ik_max_iterations": 10_000,
        "ik_tolerance": 1e-6,
        "ik_damping": 0.2,
        "max_scaling_iterations": 20,
        "scaling_safety_margin": 1.1,
    }

# ==================================================================================================

def run_fuzz_test(num_iterations: int) -> list:
    results = []
    
    for i in range(num_iterations):
        inputs = generate_random_inputs()
        
        start_time = time.perf_counter()
        
        try:
            result = plan_trajectory(**inputs)
            
            # Basic sanity check to ensure success is actually valid
            expected_nodes = inputs["num_trajectory_steps"] + 1
            assert result.time.shape[0] == expected_nodes
            
            category = "SUCCESS"
            
        except ValueError as e:
            error_msg = str(e)
            if "Inverse kinematics failed to converge" in error_msg:
                category = "IK_FAILURE"
            elif "Kinodynamic scaling failed to converge" in error_msg:
                category = "SCALING_FAILURE"
            else:
                category = f"OTHER_VALUE_ERROR: {error_msg[:40]}"
                
        except Exception as e:
            # Catch segmentation faults, type errors, or assertion failures
            category = f"CRASH: {type(e).__name__}"
        
        end_time = time.perf_counter()
        execution_time_ms = (end_time - start_time) * 1000
        
        results.append({
            "iteration": i + 1,
            "category": category,
            "time_ms": execution_time_ms,
            "steps": inputs["num_trajectory_steps"]
        })
        
        # Print progress indicator every 10% of total iterations
        if (i + 1) % max(1, num_iterations // 10) == 0:
            print(f"Progress: {i + 1}/{num_iterations}")
    
    return results

# ==================================================================================================

def print_summary(results: list):
    print("\n" + "=" * 80)
    print("FUZZING PERFORMANCE SUMMARY")
    print("=" * 80)
    
    categories = {}
    for res in results:
        cat = res["category"]
        if cat not in categories:
            categories[cat] = {"count": 0, "times": [], "max_steps": 0}
        
        categories[cat]["count"] += 1
        categories[cat]["times"].append(res["time_ms"])
        if res["steps"] > categories[cat]["max_steps"]:
            categories[cat]["max_steps"] = res["steps"]
    
    total_runs = len(results)
    
    for cat, data in categories.items():
        times = sorted(data["times"])
        avg_time = sum(times) / len(times)
        min_time = times[0]
        max_time = times[-1]
        median_time = times[len(times) // 2]
        percentage = (data["count"] / total_runs) * 100
        
        print(f"\n[{cat}]")
        print(f"  Occurrences : {data['count']} ({percentage:.1f}%)")
        print(f"  Max Steps   : {data['max_steps']}")
        print(f"  Time (ms)   : Min={min_time:6.2f} | Avg={avg_time:6.2f} | Max={max_time:6.2f} | Median={median_time:6.2f}")
    
    print("=" * 80 + "\n")

# ==================================================================================================

if __name__ == "__main__":
    print("Starting fuzz performance test...")
    
    results = run_fuzz_test(num_iterations=10_000)
    print_summary(results)
    
    # Exit with error code if any crashes occurred, making it CI/CD friendly
    has_crashes = any("CRASH" in res["category"] for res in results)
    if has_crashes:
        print("FATAL: One or more tests resulted in a crash.")
        sys.exit(1)

# ==================================================================================================
