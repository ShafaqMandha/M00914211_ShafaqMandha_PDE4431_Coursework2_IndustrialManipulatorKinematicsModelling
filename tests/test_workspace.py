"""
PDE4431 Coursework 2
Workspace Analysis Tests

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Description:
Unit tests for workspace sampling, workspace boundaries
and 3D working-envelope generation.
"""

import numpy as np
import pytest

from main.prrr_robot import (
    calculate_workspace,
    analyse_workspace,
    generate_workspace_envelope,
    PRISMATIC_MIN,
    PRISMATIC_MAX
)


# ==============================================================================
# WORKSPACE SAMPLING TESTS
# ==============================================================================

def test_workspace_returns_correct_shape():
    workspace = calculate_workspace(100)

    assert workspace.shape == (100, 3)


def test_workspace_contains_finite_values():
    workspace = calculate_workspace(100)

    assert np.all(np.isfinite(workspace))


def test_workspace_is_reproducible():
    first = calculate_workspace(100, seed=42)
    second = calculate_workspace(100, seed=42)

    assert np.allclose(first, second)


def test_workspace_respects_vertical_reach():
    workspace = calculate_workspace(1000)

    maximum_arm_reach = 0.5 + 0.4

    assert np.min(workspace[:, 2]) >= (
        PRISMATIC_MIN - maximum_arm_reach - 1e-9
    )

    assert np.max(workspace[:, 2]) <= (
        PRISMATIC_MAX + maximum_arm_reach + 1e-9
    )


def test_workspace_respects_maximum_radial_reach():
    workspace = calculate_workspace(1000)

    radial_distances = np.sqrt(
        workspace[:, 0] ** 2 + workspace[:, 1] ** 2
    )

    assert np.max(radial_distances) <= 0.9 + 1e-9


# ==============================================================================
# WORKSPACE ANALYSIS TESTS
# ==============================================================================

def test_workspace_analysis_returns_expected_keys():
    workspace = calculate_workspace(100)

    report = analyse_workspace(workspace)

    expected_keys = {
        "minimum",
        "maximum",
        "x_range",
        "y_range",
        "z_range",
        "maximum_radial_reach",
        "sample_count"
    }

    assert set(report.keys()) == expected_keys


def test_workspace_analysis_returns_correct_sample_count():
    workspace = calculate_workspace(250)

    report = analyse_workspace(workspace)

    assert report["sample_count"] == 250


def test_workspace_minimum_and_maximum_are_valid():
    workspace = calculate_workspace(1000)

    report = analyse_workspace(workspace)

    assert np.all(report["minimum"] <= report["maximum"])


def test_workspace_radial_reach_is_valid():
    workspace = calculate_workspace(1000)

    report = analyse_workspace(workspace)

    assert 0 <= report["maximum_radial_reach"] <= 0.9 + 1e-9


# ==============================================================================
# WORKSPACE ENVELOPE TESTS
# ==============================================================================

def test_workspace_envelope_returns_three_mesh_arrays():
    workspace = calculate_workspace(1000)

    X, Y, Z = generate_workspace_envelope(workspace)

    assert X.ndim == 2
    assert Y.ndim == 2
    assert Z.ndim == 2


def test_workspace_envelope_arrays_have_matching_shapes():
    workspace = calculate_workspace(1000)

    X, Y, Z = generate_workspace_envelope(workspace)

    assert X.shape == Y.shape
    assert Y.shape == Z.shape


def test_workspace_envelope_has_expected_dimensions():
    workspace = calculate_workspace(1000)

    X, Y, Z = generate_workspace_envelope(
        workspace,
        z_bins=50,
        angle_samples=30
    )

    assert X.shape == (50, 30)
    assert Y.shape == (50, 30)
    assert Z.shape == (50, 30)


def test_workspace_envelope_contains_finite_values():
    workspace = calculate_workspace(1000)

    X, Y, Z = generate_workspace_envelope(workspace)

    assert np.all(np.isfinite(X))
    assert np.all(np.isfinite(Y))
    assert np.all(np.isfinite(Z))


def test_workspace_envelope_respects_radial_reach():
    workspace = calculate_workspace(5000)

    X, Y, Z = generate_workspace_envelope(workspace)

    radial_distances = np.sqrt(X ** 2 + Y ** 2)

    assert np.max(radial_distances) <= 0.9 + 1e-9


def test_workspace_envelope_rejects_invalid_height_bins():
    workspace = calculate_workspace(1000)

    with pytest.raises(ValueError):
        generate_workspace_envelope(workspace, z_bins=1)


def test_workspace_envelope_rejects_invalid_angle_samples():
    workspace = calculate_workspace(1000)

    with pytest.raises(ValueError):
        generate_workspace_envelope(workspace, angle_samples=2)


def test_workspace_envelope_rejects_non_integer_bins():
    workspace = calculate_workspace(1000)

    with pytest.raises(ValueError):
        generate_workspace_envelope(workspace, z_bins=10.5)


# ==============================================================================
# INVALID INPUT TESTS
# ==============================================================================

def test_workspace_rejects_zero_samples():
    with pytest.raises(ValueError):
        calculate_workspace(0)


def test_workspace_rejects_negative_samples():
    with pytest.raises(ValueError):
        calculate_workspace(-10)


def test_workspace_rejects_non_integer_samples():
    with pytest.raises(ValueError):
        calculate_workspace(10.5)


def test_workspace_rejects_boolean_sample_count():
    with pytest.raises(ValueError):
        calculate_workspace(True)


def test_workspace_analysis_rejects_empty_data():
    with pytest.raises(ValueError):
        analyse_workspace(np.empty((0, 3)))


def test_workspace_analysis_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        analyse_workspace(np.array([1, 2, 3]))


def test_workspace_analysis_rejects_non_finite_values():
    with pytest.raises(ValueError):
        analyse_workspace(
            np.array([[1.0, 2.0, np.nan]])
        )


def test_workspace_envelope_rejects_empty_data():
    with pytest.raises(ValueError):
        generate_workspace_envelope(np.empty((0, 3)))
