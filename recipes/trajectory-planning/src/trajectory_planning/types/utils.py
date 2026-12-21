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
# recipes/trajectory-planning/src/trajectory_planning/types/utils.py
# ==================================================================================================

from typing import Callable
import numpy as np

# ==================================================================================================

def validate_numpy_float64(value: np.ndarray) -> None:
    """
    Validate that the array has `float64` dtype.

    Parameters
    ----------
    value : np.ndarray
        Array to validate.

    Raises
    ------
    TypeError
        If `value` does not have `float64` dtype.
    """
    if value.dtype != np.float64:
        raise TypeError(
            f"Expected dtype float64, got {value.dtype}."
        )

# ==================================================================================================

def validate_contiguous(value: np.ndarray) -> None:
    """
    Validate that the array is C-contiguous in memory.

    Parameters
    ----------
    value : np.ndarray
        Array to validate.

    Raises
    ------
    ValueError
        If `value` is not C-contiguous in memory.
    """
    if not value.flags["C_CONTIGUOUS"]:
        raise ValueError(
            "Expected C-contiguous memory layout."
        )

# ==================================================================================================

def validate_finite(value: np.ndarray) -> None:
    """
    Validate that the array contains only finite values.

    Parameters
    ----------
    value : np.ndarray
        Array to validate.

    Raises
    ------
    ValueError
        If `value` contains `NaN` or `Inf` values.
    """
    if not np.all(np.isfinite(value)):
        raise ValueError(
            "Expected all values to be finite, got NaN or Inf."
        )

# ==================================================================================================

def validate_shape(expected_shape: tuple[int, ...]) -> Callable[[np.ndarray], None]:
    """
    Create a validator function for a specific array shape.

    Parameters
    ----------
    expected_shape : tuple[int, ...]
        Expected shape. Use `-1` for variable dimensions.

    Returns
    -------
    Callable[[np.ndarray], None]
        Validator function.

    Raises
    ------
    ValueError
        If the input array does not match `expected_shape`.
    """
    def validator(value: np.ndarray) -> None:
        """
        Validate the shape of the input array.

        Parameters
        ----------
        value : np.ndarray
            Array to validate.

        Raises
        ------
        ValueError
            If the number of dimensions or specific dimension sizes
            do not match `expected_shape`.
        """
        if value.ndim != len(expected_shape):
            raise ValueError(
                f"Expected {len(expected_shape)}D array, got {value.ndim}D array."
            )

        for actual, expected in zip(value.shape, expected_shape):
            if expected != -1 and actual != expected:
                raise ValueError(
                    f"Expected shape {expected_shape}, got {value.shape}."
                )

    return validator

# ==================================================================================================

def validate_se3(value: np.ndarray) -> None:
    """
    Validate SE(3) matrix properties.

    Parameters
    ----------
    value : np.ndarray
        4x4 matrix to validate.

    Raises
    ------
    ValueError
        If the matrix does not satisfy SE(3) properties:
        - Last row is not [0, 0, 0, 1].
        - Rotation matrix R is not orthogonal (`R @ R^T = I`).
        - Determinant of R is not 1 (`det(R) = 1`).
    """
    last_row = value[3, :]

    if not np.allclose(
        last_row,
        [0.0, 0.0, 0.0, 1.0],
        rtol=1e-9,
        atol=1e-12
    ):
        raise ValueError(
            f"Expected last row to be [0, 0, 0, 1], got {list(last_row)}."
        )

    R = value[:3, :3]

    if not np.allclose(R @ R.T, np.eye(3), rtol=1e-9, atol=1e-9):
        raise ValueError(
            "Expected rotation matrix to be orthogonal (R @ R^T = I)."
        )

    det_R = np.linalg.det(R)

    if not np.isclose(det_R, 1.0, rtol=1e-9, atol=1e-9):
        raise ValueError(
            f"Expected rotation matrix determinant to be 1.0, got {det_R}."
        )

# ==================================================================================================

def validate_constraints(value: np.ndarray) -> None:
    """
    Validate joint constraints.

    Parameters
    ----------
    value : np.ndarray
        6x8 constraints array.

    Raises
    ------
    ValueError
        If constraints violate physical requirements:
        - Minimum bound is not strictly less than maximum bound for position,
          velocity, acceleration, or torque.
        - Velocity, acceleration or torque bounds do not include `0.0`.
    """
    for i in range(6):
        c = value[i]

        pos_min, pos_max = c[0], c[1]
        vel_min, vel_max = c[2], c[3]
        acc_min, acc_max = c[4], c[5]
        tau_min, tau_max = c[6], c[7]

        if pos_min >= pos_max:
            raise ValueError(
                f"Expected constraints[{i}] position_min < position_max, "
                f"got {pos_min} >= {pos_max}."
            )

        if vel_min >= vel_max:
            raise ValueError(
                f"Expected constraints[{i}] velocity_min < velocity_max, "
                f"got {vel_min} >= {vel_max}."
            )

        if acc_min >= acc_max:
            raise ValueError(
                f"Expected constraints[{i}] acceleration_min < acceleration_max, "
                f"got {acc_min} >= {acc_max}."
            )

        if tau_min >= tau_max:
            raise ValueError(
                f"Expected constraints[{i}] torque_min < torque_max, "
                f"got {tau_min} >= {tau_max}."
            )

        if not (vel_min <= 0.0 <= vel_max):
            raise ValueError(
                f"Expected constraints[{i}] velocity bounds to include 0.0, "
                f"got [{vel_min}, {vel_max}]."
            )

        if not (tau_min <= 0.0 <= tau_max):
            raise ValueError(
                f"Expected constraints[{i}] torque bounds to include 0.0, "
                f"got [{tau_min}, {tau_max}]."
            )

        if not (acc_min <= 0.0 <= acc_max):
            raise ValueError(
                f"Expected constraints[{i}] acceleration bounds to include 0.0, "
                f"got [{acc_min}, {acc_max}]."
            )

# ==================================================================================================

def validate_masses(value: np.ndarray) -> None:
    """
    Validate link masses.

    Parameters
    ----------
    value : np.ndarray
        Array of 6 masses.

    Raises
    ------
    ValueError
        If any mass is not strictly positive.
    """
    if np.any(value <= 0.0):
        raise ValueError(
            f"Expected all link masses to be strictly positive, "
            f"got minimum value {np.min(value)}."
        )

# ==================================================================================================

def validate_inertia_tensors(value: np.ndarray) -> None:
    """
    Validate inertia tensors.

    Parameters
    ----------
    value : np.ndarray
        6x3x3 array of inertia tensors.

    Raises
    ------
    ValueError
        If tensors violate physical requirements:
        - Tensor is not symmetric (`I = I^T`).
        - Tensor is not positive-definite (eigenvalues `<= 0`).
        - Eigenvalues l1, l2, l3 (sorted) do not satisfy the triangle 
          inequality (`l1 + l2 >= l3`).
    """
    for i in range(6):
        I = value[i]

        if not np.allclose(I, I.T, rtol=1e-9, atol=1e-12):
            raise ValueError(
                f"Expected inertia_tensors[{i}] to be symmetric."
            )

        eigvals = np.linalg.eigvalsh(I)

        if np.any(eigvals <= 0.0):
            raise ValueError(
                f"Expected inertia_tensors[{i}] to be positive-definite, "
                f"got eigenvalues {eigvals}."
            )

        l1, l2, l3 = sorted(eigvals)

        if not (l1 + l2 >= l3 - 1e-12):
            raise ValueError(
                f"Expected inertia_tensors[{i}] eigenvalues to satisfy "
                f"triangle inequality, got {eigvals}."
            )

# ==================================================================================================

def validate_time_grid(value: np.ndarray) -> None:
    """
    Validate time grid.

    Parameters
    ----------
    value : np.ndarray
        1D array of time nodes.

    Raises
    ------
    ValueError
        If the time grid violates requirements:
        - Array has fewer than 2 elements.
        - Time grid is not strictly increasing.
        - Time grid does not start at 0.0.
    """
    if value.shape[0] < 2:
        raise ValueError(
            f"Expected time grid to have at least 2 elements, got {value.shape[0]}."
        )

    if not np.all(np.diff(value) > 0):
        raise ValueError(
            "Expected time grid to be strictly increasing, got non-increasing elements."
        )

    if not np.isclose(value[0], 0.0, rtol=1e-9, atol=1e-12):
        raise ValueError(
            f"Expected time grid to start at 0.0, got {value[0]}."
        )

# ==================================================================================================

def validate_positive(value: float | int) -> None:
    """
    Validate that a numeric value is strictly positive.

    Parameters
    ----------
    value : float | int
        Number to validate.

    Raises
    ------
    ValueError
        If `value` is not strictly positive.
    """
    if value <= 0:
        raise ValueError(
            f"Expected a strictly positive value, got {value}."
        )

# ==================================================================================================

def validate_at_least_one(value: float | int) -> None:
    """
    Validate that a numeric value is not less than `1.0`.

    Parameters
    ----------
    value : float | int
        Number to validate.

    Raises
    ------
    ValueError
        If `value` is less than `1.0`.
    """
    if value < 1.0:
        raise ValueError(
            f"Expected a value >= 1.0, got {value}."
        )

# ==================================================================================================
