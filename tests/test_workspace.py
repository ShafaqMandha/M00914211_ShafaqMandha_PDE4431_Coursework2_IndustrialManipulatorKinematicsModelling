"""
PDE4431 Coursework 2
Workspace Analysis Tests

Name: Shafaq Mandha
MISIS: M00914211
Module: PDE4431 Robot Manipulation
Task: Coursework 2

Description:
Unit tests for reachable workspace calculation,
workspace boundaries and invalid inputs.
"""

import numpy as np
import pytest

from main import (
    calculate_workspace,
    analyse_workspace,
    PRISMATIC_MIN,
    PRISMATIC_MAX
)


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


def test_workspace_rejects_empty_data():
    with pytest.raises(ValueError):
        analyse_workspace(np.empty((0, 3)))


def test_workspace_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        analyse_workspace(np.array([1, 2, 3]))


def test_workspace_rejects_non_finite_values():
    with pytest.raises(ValueError):
        analyse_workspace(
            np.array([[1.0, 2.0, np.nan]])
        )
