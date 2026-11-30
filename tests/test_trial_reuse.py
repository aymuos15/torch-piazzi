"""Without a ``value_fun`` a trial point is evaluated once, and its model reused if the trial is accepted (#75).

A solver that is given a ``system`` but no ``value_fun`` compares trial points by the loss that the system returns.
It used to drop the rest of that evaluation, and evaluate the system again at the accepted point: two evaluations of the
expensive system at one point, the first one counted as a value-only evaluation.
"""

import gc

import pytest
import torch

import piazzi

F64 = torch.float64
METHODS = ["lm", "gn", "dogleg", "trf"]


def exp_problem():
    t = torch.linspace(0, 4, 30, dtype=F64)
    y = 2.5 * torch.exp(-1.3 * t) + 0.01 * torch.sin(7 * t)
    return lambda th: th[0] * torch.exp(-th[1] * t) - y


def options(method):
    """Settings that make the solver reject some trials from X0 (a long step, a large first trust region)."""
    return {"lm": {"max_step": 1e3}, "gn": {"max_step": 1e3}, "dogleg": {}, "trf": {"initial_radius": 50.0}}[method]


class Counting:
    """The residual-model system that records the points where it is evaluated."""

    def __init__(self, fun):
        self.base, self.points = piazzi.residual_model(fun), []

    def __call__(self, x):
        self.points.append(tuple(x.tolist()))
        return self.base(x)


X0 = torch.tensor([0.2, 3.0], dtype=F64)


@pytest.mark.parametrize("method", METHODS)
def test_a_trial_point_is_evaluated_once_without_a_value_fun(method):
    system = Counting(exp_problem())
    res = piazzi.least_squares_system(system, X0, method=method, **options(method))
    assert len(system.points) == len(set(system.points)), "the system was evaluated twice at one point"
    # Every call of the system is a full evaluation, and is counted as one.
    assert len(system.points) == res.n_system and res.n_fun == 0


@pytest.mark.parametrize("method", METHODS)
def test_the_run_is_the_same_with_and_without_a_value_fun(method):
    fun = exp_problem()
    with_value = Counting(fun)
    # The loss of the system itself, bit for bit: another sum of squares rounds differently on some BLAS builds, and
    # a trial near an acceptance threshold could then be decided differently.
    reference = piazzi.residual_model(fun)
    value_fun = lambda x: reference(x).loss  # noqa: E731
    res_with = piazzi.least_squares_system(with_value, X0, method=method, value_fun=value_fun, **options(method))
    assert res_with.n_fun > 0, "the start must reject some trials, or the test says nothing"
    assert len(with_value.points) == res_with.n_system  # the trials cost the loss alone
    without = Counting(fun)
    res = piazzi.least_squares_system(without, X0, method=method, **options(method))
    torch.testing.assert_close(res.x, res_with.x)
    assert res.n_iter == res_with.n_iter
    # The same trials, all of them full evaluations of the system, each once: a trial that is accepted costs one
    # evaluation, not a value-only one and a full one, so the count is between the two.
    assert res_with.n_system <= res.n_system <= res_with.n_system + res_with.n_fun


def test_the_callback_sees_the_evaluations_of_the_trials():
    infos = []
    system = Counting(exp_problem())
    res = piazzi.least_squares_system(system, X0, method="lm", callback=infos.append, max_step=1e3)
    assert infos[-1].n_system == res.n_system and infos[-1].n_fun == 0


@pytest.mark.parametrize("with_value_fun", [False, True])
def test_a_rejected_trial_is_not_evaluated_again_when_the_dogleg_retries_the_same_step(with_value_fun):
    """Shrinking the radius does not change a Gauss-Newton step that is well inside it: same point, same loss."""
    fun = exp_problem()
    system, values = Counting(fun), []

    def value_fun(x):
        values.append(tuple(x.tolist()))
        return 0.5 * (fun(x) ** 2).sum()

    kwargs = {"value_fun": value_fun} if with_value_fun else {}
    piazzi.least_squares_system(system, X0, method="dogleg", **kwargs)
    assert len(values) == len(set(values)), "a point was evaluated for its loss twice"
    assert len(system.points) == len(set(system.points)), "the system was evaluated twice at one point"


@pytest.mark.parametrize("with_value_fun", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_the_aux_is_that_of_the_accepted_point_when_the_trial_model_is_reused(method, with_value_fun):
    """The aux comes with the model of a trial: it must be that of the point that is accepted, not of a rejected one."""
    fun = exp_problem()
    base = piazzi.residual_model(fun)

    def system(x):
        model = base(x)
        return model.loss, model.g, model.H, {"x": x.clone()}

    kwargs = {"value_fun": lambda x: base(x).loss} if with_value_fun else {}
    infos = []
    res = piazzi.least_squares_system(
        system, X0, method=method, has_aux=True, callback=infos.append, **options(method), **kwargs
    )
    # Some trials were evaluated and not accepted (inside an iteration, for a line search), or the test says nothing.
    accepted = sum(info.accepted for info in infos)
    assert res.n_system + res.n_fun > accepted + 1
    assert torch.equal(res.aux["x"], res.x)
    for info in infos:  # accepted or not, info.aux belongs to info.x
        assert torch.equal(info.aux["x"], info.x)


@pytest.mark.parametrize("method", METHODS)
def test_a_rejected_trial_model_is_not_kept_through_the_next_evaluation(method):
    """At any call of the system, only the model of the current point is alive: no stale model of a rejected trial."""
    from piazzi._local_quadratic_model import LocalQuadraticModel

    base = piazzi.residual_model(exp_problem())
    alive = []

    def system(x):
        gc.collect()
        # `type(o) is`, not isinstance: that would touch the deprecated attributes of every module in the heap
        alive.append(sum(type(o) is LocalQuadraticModel for o in gc.get_objects()))
        return base(x)

    res = piazzi.least_squares_system(system, X0, method=method, **options(method))
    assert res.n_system > 5 and max(alive) <= 1, alive
