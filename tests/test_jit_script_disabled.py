"""``jit_script_disabled``: third-party packages that decorate with ``@torch.jit.script`` import on torch 2.16."""

import warnings

import pytest
import torch

from piazzi._tensors import jit_script_disabled


def test_script_is_a_no_op_while_missing_and_removed_afterwards(monkeypatch):
    # PyTorch 2.16 removed torch.jit.script; reproduce that on any version.
    monkeypatch.delattr(torch.jit, "script", raising=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with jit_script_disabled("a-package"):

            @torch.jit.script
            def f(x):
                return x + 1

    assert callable(f) and not isinstance(f, torch.jit.ScriptFunction)
    assert f(1) == 2
    assert not hasattr(torch.jit, "script")
    assert [w.category for w in caught] == [UserWarning]
    assert "disabled torch.jit.script while importing a-package" in str(caught[0].message)


def test_an_existing_script_is_left_alone():
    if not hasattr(torch.jit, "script"):
        pytest.skip("torch.jit.script is gone in this torch")
    original = torch.jit.script
    with jit_script_disabled("a-package"):  # no warning (they are errors here): nothing was disabled
        assert torch.jit.script is original
    assert torch.jit.script is original
