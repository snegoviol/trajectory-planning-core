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
# recipes/trajectory-planning/src/trajectory_planning/types/__init__.py
# ==================================================================================================

from dataclasses import dataclass
import numpy as np
from .utils import (
    validate_numpy_float64,
    validate_contiguous,
    validate_finite,
    validate_shape,
    validate_se3,
    validate_constraints,
    validate_masses,
    validate_inertia_tensors,
    validate_time_grid,
    validate_positive,
    validate_at_least_one
)

# ==================================================================================================

@dataclass
class TrajectoryPlanningInput:
    """
    Input data required for trajectory planning.

    The container contains the initial robot state, target end-effector
    pose, robot model parameters, physical constraints, and numerical
    parameters used by the trajectory planning algorithm.

    Instance Attributes
    -------------------
    initial_joint_positions : np.ndarray
        Initial joint positions of the robot, with shape `(6,)`.
        Validated to lie within the position limits.
        Validated to ensure `float64` dtype, contiguity, and finite values.
    target_pose : np.ndarray
        Target end-effector pose represented by an SE(3) homogeneous
        transformation matrix, with shape `(4, 4)`.
        Validated to ensure SE(3) properties.
    dh_parameters : np.ndarray
        Denavit-Hartenberg parameters of the robot, with shape `(6, 3)`.
        Each row contains `[a_i, d_i, alpha_i]` for the corresponding joint.
        Validated to ensure `float64` dtype, contiguity, and finite values.
    constraints : np.ndarray
        Joint constraints, with shape `(6, 8)`.
        Each row corresponds to one joint. Columns contain limits in the
        specified order: position min/max, velocity min/max, acceleration
        min/max, torque min/max. Validated to ensure `min < max`
        and that velocity, acceleration and torque bounds include `0.0`.
    masses : np.ndarray
        Masses of the robot links, with shape `(6,)`.
        Validated to ensure all masses are strictly positive.
    centers_of_mass : np.ndarray
        Centers of mass of the robot links, with shape `(6, 3)`.
        Each row contains the center-of-mass position of the corresponding
        link, expressed in the coordinate frame associated with that link.
        Validated to ensure `float64` dtype, contiguity, and finite values.
    inertia_tensors : np.ndarray
        Inertia tensors of the robot links, with shape `(6, 3, 3)`.
        Validated to ensure symmetry, positive-definiteness, and the triangle
        inequality (`lambda_1 + lambda_2 >= lambda_3`) for principal
        moments of inertia.
    gravity : np.ndarray
        Gravity acceleration vector, with shape `(3,)`.
        Validated to ensure `float64` dtype, contiguity, and finite values.
    trajectory_duration : float
        Lower bound of the trajectory duration, in seconds.
        Validated to be strictly positive.
    num_trajectory_steps : int
        Number of discrete trajectory intervals.
        The resulting trajectory contains `num_trajectory_steps + 1` time nodes.
        Validated to be `>= 1`.
    ik_max_iterations : int
        Maximum number of iterations allowed by the inverse kinematics solver.
        Validated to be `>= 1`.
    ik_tolerance : float
        Convergence tolerance used by the inverse kinematics solver.
        Validated to be strictly positive.
    ik_damping : float
        Damping coefficient used by the inverse kinematics solver.
        Validated to be strictly positive.
    max_scaling_iterations : int
        Maximum number of iterations allowed by the trajectory time-scaling
        procedure. Validated to be `>= 1`.
    scaling_safety_margin : float
        Safety margin applied during trajectory time scaling.
        Validated to be `>= 1.0`.
    """

    initial_joint_positions: np.ndarray
    target_pose: np.ndarray

    dh_parameters: np.ndarray
    constraints: np.ndarray

    masses: np.ndarray
    centers_of_mass: np.ndarray
    inertia_tensors: np.ndarray
    gravity: np.ndarray

    trajectory_duration: float
    num_trajectory_steps: int

    ik_max_iterations: int
    ik_tolerance: float
    ik_damping: float

    max_scaling_iterations: int
    scaling_safety_margin: float

    # ----------------------------------------------------------------------------------------------

    def __post_init__(self) -> None:
        """
        Validate configuration data after initialization.

        Raises
        ------
        TypeError
            If an argument has a wrong type or an array has a wrong dtype.
        ValueError
            If an argument violates a shape, numerical or physical requirement.
        """

        # Validate array types and properties.
        arrays = {
            "initial_joint_positions": (
                self.initial_joint_positions,
                (6,),
            ),
            "target_pose": (
                self.target_pose,
                (4, 4),
            ),
            "dh_parameters": (
                self.dh_parameters,
                (6, 3),
            ),
            "constraints": (
                self.constraints,
                (6, 8),
            ),
            "masses": (
                self.masses,
                (6,),
            ),
            "centers_of_mass": (
                self.centers_of_mass,
                (6, 3),
            ),
            "inertia_tensors": (
                self.inertia_tensors,
                (6, 3, 3),
            ),
            "gravity": (
                self.gravity,
                (3,),
            ),
        }

        for name, (value, expected_shape) in arrays.items():
            if not isinstance(value, np.ndarray):
                raise TypeError(f"Expected {name} to be a numpy array.")

            validate_numpy_float64(value)
            validate_contiguous(value)
            validate_finite(value)
            validate_shape(expected_shape)(value)

        # Validate SE(3) target pose.
        validate_se3(self.target_pose)

        # Validate joint constraints.
        validate_constraints(self.constraints)

        # The start configuration must respect the position limits.
        q = self.initial_joint_positions
        if np.any(q < self.constraints[:, 0]) or np.any(q > self.constraints[:, 1]):
            raise ValueError("Expected initial_joint_positions to be within position limits.")

        # Validate link masses.
        validate_masses(self.masses)

        # Validate link inertia tensors.
        validate_inertia_tensors(self.inertia_tensors)

        # Validate scalar types.
        if not isinstance(self.trajectory_duration, float):
            raise TypeError("Expected trajectory_duration to be a float.")

        if isinstance(self.num_trajectory_steps, bool) or not isinstance(
            self.num_trajectory_steps, int
        ):
            raise TypeError("Expected num_trajectory_steps to be an int.")

        if isinstance(self.ik_max_iterations, bool) or not isinstance(
            self.ik_max_iterations, int
        ):
            raise TypeError("Expected ik_max_iterations to be an int.")

        if not isinstance(self.ik_tolerance, float):
            raise TypeError("Expected ik_tolerance to be a float.")

        if not isinstance(self.ik_damping, float):
            raise TypeError("Expected ik_damping to be a float.")

        if isinstance(self.max_scaling_iterations, bool) or not isinstance(
            self.max_scaling_iterations, int
        ):
            raise TypeError("Expected max_scaling_iterations to be an int.")

        if not isinstance(self.scaling_safety_margin, float):
            raise TypeError("Expected scaling_safety_margin to be a float.")

        # Validate positive scalar values.
        validate_finite(self.trajectory_duration)
        validate_positive(self.trajectory_duration)

        validate_positive(self.num_trajectory_steps)
        validate_positive(self.ik_max_iterations)

        validate_finite(self.ik_tolerance)
        validate_positive(self.ik_tolerance)

        validate_finite(self.ik_damping)
        validate_positive(self.ik_damping)

        validate_positive(self.max_scaling_iterations)

        validate_finite(self.scaling_safety_margin)
        validate_at_least_one(self.scaling_safety_margin)

# ==================================================================================================

@dataclass
class Trajectory:
    """
    Representation of a robot trajectory over a discrete time grid.

    Instance Attributes
    -------------------
    time : np.ndarray
        One-dimensional array of time nodes, with shape `(N,)`.
        The time grid starts at `0.0` and is strictly increasing.
        Validated to ensure `float64` dtype, contiguity, finite values, and monotonicity.
    positions : np.ndarray
        Joint positions at each time node, with shape `(N, 6)`.
        Validated to ensure `float64` dtype, contiguity, and finite values.
    velocities : np.ndarray
        Joint velocities at each time node, with shape `(N, 6)`.
        Validated to ensure `float64` dtype, contiguity, and finite values.
    accelerations : np.ndarray
        Joint accelerations at each time node, with shape `(N, 6)`.
        Validated to ensure `float64` dtype, contiguity, and finite values.
    torques : np.ndarray
        Joint torques at each time node, with shape `(N, 6)`.
        Validated to ensure `float64` dtype, contiguity, and finite values.
    """

    time: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray
    torques: np.ndarray

    # ----------------------------------------------------------------------------------------------

    def __post_init__(self) -> None:
        """
        Validate trajectory data after initialization.

        Raises
        ------
        TypeError
            If a field is not a numpy array of dtype `float64`.
        ValueError
            If shapes, finiteness or the time grid are invalid.
        """

        arrays = {
            "time": (self.time, (-1,)),
            "positions": (self.positions, (-1, 6)),
            "velocities": (self.velocities, (-1, 6)),
            "accelerations": (self.accelerations, (-1, 6)),
            "torques": (self.torques, (-1, 6)),
        }

        for value, expected_shape in arrays.values():
            if not isinstance(value, np.ndarray):
                raise TypeError("Expected trajectory data to be numpy arrays.")

            validate_numpy_float64(value)
            validate_contiguous(value)
            validate_finite(value)
            validate_shape(expected_shape)(value)

        # Validate time grid.
        validate_time_grid(self.time)

        # All trajectory arrays must have the same number of time nodes.
        num_time_nodes = self.time.shape[0]

        for name, (value, _) in arrays.items():
            if value.shape[0] != num_time_nodes:
                raise ValueError(
                    f"Expected {name} to contain {num_time_nodes} time nodes, "
                    f"got {value.shape[0]}."
                )

# ==================================================================================================
