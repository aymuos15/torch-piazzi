"""Options of the test suite."""

from __future__ import annotations


def pytest_addoption(parser):
    group = parser.getgroup("bal", "the BAL regression benchmark (tests/test_bal_benchmark.py)")
    group.addoption(
        "--bal-device",
        default="cpu",
        help="device of the objective, such as cuda or mps (default: cpu). Runs on another configuration than the "
        "default are compared with their own baseline, tests/bal_baseline.<config>.json",
    )
    group.addoption("--bal-dtype", default="float64", choices=("float32", "float64"), help="default: float64")
    group.addoption(
        "--bal-placement",
        default="cpu64",
        choices=("cpu64", "device"),
        help="where the normal equations are solved: cpu64, in float64 on the CPU (piazzi's default), or device, "
        "on the device in the dtype of the objective",
    )


def pytest_configure(config):
    options = [config.getoption(f"--bal-{name}") for name in ("device", "dtype", "placement")]
    if options != ["cpu", "float64", "cpu64"]:  # check another configuration at once, not once per test
        import bal_benchmark  # imported only then: it imports piazzi.benchmark
        import pytest

        try:
            bal_benchmark.Config(*options)
        except ValueError as err:
            raise pytest.UsageError(str(err)) from err
