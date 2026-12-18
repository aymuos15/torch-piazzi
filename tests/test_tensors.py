"""Tests of the helpers of ``piazzi._tensors``."""

import math

import pytest
import torch

from piazzi._tensors import underflow_safe_norm


def t(*values):
    return torch.tensor(values, dtype=torch.float64)


def test_underflow_safe_norm_keeps_what_the_plain_norm_loses():
    """``torch.linalg.norm`` squares the entries: 0 below about 1e-162 (and inf above 1e154) for a nonzero vector."""
    tiny = t(-1.5530e-163, 1.5530e-163, -6.8707e-163)
    assert tiny.norm().item() == 0.0  # the plain norm underflows
    assert underflow_safe_norm(tiny) == pytest.approx(math.sqrt(2 * 1.5530**2 + 6.8707**2) * 1e-163, rel=1e-12)
    assert t(1e200, 1e200).norm().item() == math.inf  # and overflows
    assert underflow_safe_norm(t(1e200, 1e200)) == pytest.approx(math.sqrt(2) * 1e200, rel=1e-12)


def test_underflow_safe_norm_agrees_with_the_plain_norm_where_that_is_exact():
    assert underflow_safe_norm(t(3.0, 4.0)) == pytest.approx(5.0, rel=1e-15)
    assert underflow_safe_norm(t(0.0, 0.0)) == 0.0


def test_underflow_safe_norm_of_a_non_finite_vector_is_not_zero():
    """A caller divides by the norm, so NaN must stay NaN (0 would raise ZeroDivisionError)."""
    assert math.isnan(underflow_safe_norm(t(math.nan, 1.0)))
    assert not math.isfinite(underflow_safe_norm(t(math.inf, 1.0)))
