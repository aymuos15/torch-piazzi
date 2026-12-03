"""The benchmark registry: names, aliases, dtypes, the starting points and the families."""

import math
import subprocess
import sys

import pytest
import torch

import piazzi
import piazzi.benchmark
from piazzi.benchmark import _registry

# Problems that need a download (cached in data/downloads): not run in CI, like the NIST regression test.
needs_data = pytest.mark.slow


def test_importing_piazzi_does_not_load_the_benchmarks():
    code = "import sys, piazzi; sys.exit('piazzi.benchmark' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_list_problems_gives_canonical_names_and_aliases(monkeypatch):
    monkeypatch.setitem(_registry._ALIASES, "mgh.box", ("mgh.pb12", {}))
    monkeypatch.setitem(_registry._ALIASES, "mgh.box3d", ("mgh.pb12", {}))
    listing = piazzi.benchmark.list_problems()
    assert listing["mgh.pb12"] == ("mgh.box", "mgh.box3d")
    assert listing["mgh.pb3"] == ()
    assert "mgh.box" not in listing  # an alias is never listed as a problem of its own
    assert piazzi.benchmark.list_problems("nope") == {}


def test_a_family_filter_matches_aliases_and_dotted_prefixes():
    mgh = piazzi.benchmark.list_problems("mgh")
    assert mgh["scipy.rosen"] == ("mgh.pb1",)  # problem 1 of the family, under its canonical name
    assert "mgh.pb3" in mgh
    assert all(n.startswith("nist.strd.") for n in piazzi.benchmark.list_problems("nist.strd"))
    assert set(piazzi.benchmark.list_problems("nist")) == set(piazzi.benchmark.list_problems("nist.strd"))
    assert piazzi.benchmark.list_problems("mg") == {}  # a family is a whole dotted component, not a string prefix


def test_an_alias_gives_the_problem_under_its_canonical_name(monkeypatch):
    monkeypatch.setitem(_registry._ALIASES, "mgh.box", ("mgh.pb12", {}))
    assert piazzi.benchmark.get_problem("mgh.box").name == "mgh.pb12"
    assert piazzi.benchmark.get_problem("mgh.pb1").name == "scipy.rosen"


def test_an_unknown_name_suggests_close_ones():
    with pytest.raises(ValueError, match=r"unknown benchmark problem 'mgh.pb1x'; did you mean 'mgh\.pb\d+'"):
        piazzi.benchmark.get_problem("mgh.pb1x")


def test_a_problem_without_parameters_rejects_them():
    with pytest.raises(TypeError, match="n"):
        piazzi.benchmark.get_problem("mgh.pb3", n=4)


LOCAL = [n for n in piazzi.benchmark.list_problems() if not n.startswith(("nist.", "bal."))]


@pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_tensors_have_the_requested_dtype_and_the_residuals_follow_it(dtype, default_dtype):
    """Also when PyTorch's default dtype differs from the requested one: the notebooks set it to float64, and a
    ``torch.where(cond, 0.0, 0.5)`` in problem 7 made its float32 residuals float64."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(default_dtype)
    try:
        _check_dtypes(dtype)
    finally:
        torch.set_default_dtype(previous)


def _check_dtypes(dtype):
    for name in LOCAL:
        pb = piazzi.benchmark.get_problem(name, dtype=dtype)
        assert all(s.dtype == dtype for s in pb.starts), name
        if pb.bounds is not None:
            assert pb.bounds[0].dtype == dtype
        r = pb.fun(pb.x0) if pb.fun is not None else pb.objective(pb.x0)
        assert r.dtype == dtype, name
        assert torch.isfinite(r).all(), name


def test_the_bounded_mgh_starts_are_projected_onto_the_bounds():
    pb = piazzi.benchmark.get_problem("mgh.pb12", bounded=True)
    assert pb.bounds is not None
    # x0 = (0, 10, 20) is above the upper bound 9.5; 10 x0 and 100 x0 are clipped to the upper bounds (2, 9.5, 20).
    assert [s.tolist() for s in pb.starts] == [[0.0, 9.5, 20.0]] * 3
    pb = piazzi.benchmark.get_problem("mgh.pb4", bounded=True)  # (1, 1), (10, 10), then clipped at 100
    assert [s.tolist() for s in pb.starts] == [[1.0, 1.0], [10.0, 10.0], [100.0, 100.0]]
    for name in ("mgh.pb3", "mgh.pb11", "mgh.pb14", "mgh.pb18"):
        pb = piazzi.benchmark.get_problem(name, bounded=True)
        assert pb.bounds is not None
        for x in pb.starts:
            assert ((x >= pb.bounds[0]) & (x <= pb.bounds[1])).all(), name
    # Without bounds, nothing is projected
    assert piazzi.benchmark.get_problem("mgh.pb12").starts[1].tolist() == [0.0, 100.0, 200.0]


def test_log_relative_error_counts_digits_as_ceres_does():
    beale = piazzi.benchmark.get_problem("mgh.pb5")  # optimum 0
    assert beale.log_relative_error(0.5e-4) == pytest.approx(4.0)  # 2 * cost = 1e-4, divisor 1
    brown = piazzi.benchmark.get_problem("mgh.pb4", bounded=True)  # optimum 2 * cost = 784
    assert brown.optimal_cost == 392.0
    assert brown.log_relative_error(392.0 * (1 + 1e-6)) == pytest.approx(6.0)
    assert brown.log_relative_error(392.0) == pytest.approx(300.0)  # exact: capped, not infinite
    assert math.isfinite(brown.log_relative_error(392.0))


def test_log_relative_error_and_parameter_digits_need_a_known_optimum():
    pb = piazzi.benchmark.BenchmarkProblem("x.unknown", "No optimum", lambda x: x, (torch.zeros(1),))
    with pytest.raises(ValueError, match=r"optimum.*not known"):
        pb.log_relative_error(0.0)
    with pytest.raises(ValueError, match=r"minimiser.*not known"):
        pb.parameter_digits(torch.zeros(1))


def test_a_problem_needs_residuals_or_a_scalar_objective():
    with pytest.raises(ValueError, match="neither residuals nor a scalar objective"):
        piazzi.benchmark.BenchmarkProblem("x.empty", "Empty", None, (torch.zeros(1),))


def test_properties():
    pb = piazzi.benchmark.get_problem("mgh.pb18")
    assert (pb.family, pb.n, pb.is_least_squares) == ("mgh", 6, True)
    assert torch.equal(pb.x0, pb.starts[0])


# The scipy family.


def test_rosen_is_the_n_dimensional_rosenbrock_function_and_problem_1_of_mgh():
    pb = piazzi.benchmark.get_problem("scipy.rosen")
    assert pb.n == 2
    assert pb.x0.tolist() == [-1.2, 1.0]
    assert pb.optimal_cost == 0.0
    assert pb.fun is not None
    assert pb.fun(pb.x_star).abs().max() == 0
    # The scalar objective is |r|^2, twice the cost: the literature's Rosenbrock function.
    assert pb.objective(pb.x0).item() == pytest.approx(24.2)
    assert 0.5 * pb.fun(pb.x0).square().sum().item() == pytest.approx(12.1)
    pb10 = piazzi.benchmark.get_problem("scipy.rosen", n=10)
    assert pb10.x0.tolist() == [-1.2, 1.0] * 5
    assert pb10.fun is not None
    assert pb10.fun(pb10.x0).shape == (18,)
    assert pb10.objective(pb10.x0).item() == pytest.approx(pb10.fun(pb10.x0).square().sum().item())
    assert piazzi.benchmark.get_problem("scipy.rosen", n=3).x0.tolist() == [-1.2, 1.0, -1.2]
    with pytest.raises(ValueError, match="n >= 2"):
        piazzi.benchmark.get_problem("scipy.rosen", n=1)


def test_rosen_matches_scipy():
    scipy_optimize = pytest.importorskip("scipy.optimize")
    pb = piazzi.benchmark.get_problem("scipy.rosen", n=10)
    assert pb.objective(pb.x0).item() == pytest.approx(scipy_optimize.rosen(pb.x0.numpy()))


def test_entropy_has_no_residuals_and_its_minimiser_is_known():
    pb = piazzi.benchmark.get_problem("scipy.entropy")
    assert not pb.is_least_squares
    assert pb.fun is None
    assert pb.x_star is not None
    res = piazzi.minimize(pb.objective, pb.x0, options={"max_iter": 2000, "step_tol": 1e-10})
    assert res.fun.item() == pytest.approx(pb.objective(pb.x_star).item())


def test_the_variable_size_scipy_problems_take_their_size():
    assert piazzi.benchmark.get_problem("scipy.bvp", grid=4).n == 16
    assert piazzi.benchmark.get_problem("scipy.broyden_tridiagonal", n=7).n == 7
    assert piazzi.benchmark.get_problem("scipy.bvp").n == 100
    assert piazzi.benchmark.get_problem("scipy.broyden_tridiagonal").n == 20


# The families that download their data.


@needs_data
def test_nist_certified_parameters_give_the_certified_residual_sum_of_squares():
    names = list(piazzi.benchmark.list_problems("nist.strd"))
    assert len(names) == 27
    for name in names:
        pb = piazzi.benchmark.get_problem(name)
        assert pb.fun is not None
        assert pb.x_star is not None
        rss = pb.fun(pb.x_star).square().sum().item()
        certified = pb.metadata["certified_rss"]
        # (Lanczos1's certified RSS is 1e-25, below what its 11-digit parameters can reproduce: allow rounding of the
        # data.)
        assert abs(rss - certified) <= 1e-6 * certified + 1e-15 * pb.metadata["y"].square().sum().item(), name
        assert pb.optimal_cost == pytest.approx(0.5 * certified)
        assert pb.parameter_digits(pb.x_star) == 11.0


@needs_data
def test_nist_levels_and_starts():
    levels = {}
    for name in piazzi.benchmark.list_problems("nist.strd"):
        pb = piazzi.benchmark.get_problem(name)
        levels.setdefault(pb.metadata["level"], []).append(name)
        assert len(pb.starts) == 2
    assert {k: len(v) for k, v in levels.items()} == {"lower": 8, "average": 11, "higher": 8}


@needs_data
def test_nist_digits_ignore_the_order_of_interchangeable_terms():
    pb = piazzi.benchmark.get_problem("nist.strd.Lanczos3")
    assert pb.x_star is not None
    swapped = pb.x_star.reshape(3, 2)[[2, 0, 1]].reshape(-1)  # the same solution, with its terms in another order
    assert pb.parameter_digits(swapped) == 11.0
    assert pb.parameter_digits(pb.x_star * 1.001) == pytest.approx(3.0, abs=0.01)
    assert pb.parameter_digits(torch.full_like(pb.x_star, math.nan)) == 0.0


@needs_data
def test_nist_mgh09_is_solved_from_start_2():
    pb = piazzi.benchmark.get_problem("nist.strd.MGH09")
    assert pb.fun is not None
    res = piazzi.least_squares(pb.fun, pb.starts[1])
    assert res.converged
    assert pb.parameter_digits(res.x) > 4.0


@needs_data
def test_bal_ladybug_49():
    pb = piazzi.benchmark.get_problem("bal.ladybug_49")
    assert (pb.metadata["n_cameras"], pb.metadata["n_points"], pb.metadata["n_observations"]) == (49, 7776, 31843)
    assert pb.manifold is not None
    assert pb.blocks is not None
    assert pb.n == 49 * 19 + 7776 * 3
    assert pb.manifold.tangent_size(pb.x0) == 49 * 9 + 7776 * 3
    assert pb.fun is not None
    r = pb.fun(pb.x0)
    assert r.shape == (2 * 31843,)
    model = pb.blocks.system(pb.x0)  # the sparse system agrees with the dense residuals
    assert model.loss.item() == pytest.approx(0.5 * r.square().sum().item(), rel=1e-9)
    assert pb.objective(pb.x0).item() == pytest.approx(model.loss.item(), rel=1e-9)


# name -> the number of observations, from the header of each BAL file
BAL_SIZES = {
    "bal.ladybug_49": 31843,
    "bal.ladybug_73": 46122,
    "bal.trafalgar_21": 36455,
    "bal.trafalgar_50": 73967,
    "bal.dubrovnik_16": 83718,
    "bal.dubrovnik_88": 383937,
    "bal.ladybug_138": 85217,
    "bal.venice_52": 347173,
}


def test_every_bal_problem_has_its_sizes_checked():
    assert set(BAL_SIZES) == set(piazzi.benchmark.list_problems("bal"))


def _bal_tier(name):
    """The marker of the BAL tier of ``name``: the large problems are downloaded only by ``-m very_slow``."""
    import bal_benchmark  # tests/bal_benchmark.py, the tiers of the BAL benchmark

    return pytest.mark.very_slow if name in bal_benchmark.LARGE_PROBLEMS else needs_data


@pytest.mark.parametrize("name", [pytest.param(name, marks=_bal_tier(name)) for name in sorted(BAL_SIZES)])
def test_bal_sizes_and_best_known_cost(name):
    """The sizes are those of the BAL file name, and the best known cost is below the initial cost."""
    from piazzi.benchmark import _bal

    pb = piazzi.benchmark.get_problem(name)
    _, n_cameras, n_points = _bal.PROBLEMS[name.split(".", 1)[1]]
    assert name.endswith(f"_{n_cameras}")
    assert (pb.metadata["n_cameras"], pb.metadata["n_points"]) == (n_cameras, n_points)
    assert pb.metadata["n_observations"] == BAL_SIZES[name]
    assert pb.n == 19 * n_cameras + 3 * n_points
    assert pb.optimal_cost is None  # no certified minimum
    assert pb.blocks is not None
    assert 0 < pb.metadata["best_known_cost"] < pb.blocks.value(pb.x0).item()


@needs_data
def test_bal_dubrovnik_16_matches_ceres():
    """Ceres Solver's FAQ shows bundle_adjuster on this file: initial cost 4.185660e+06, final cost 1.803391e+04."""
    pb = piazzi.benchmark.get_problem("bal.dubrovnik_16")
    assert pb.blocks is not None
    assert pb.blocks.value(pb.x0).item() == pytest.approx(4.185660e06, rel=1e-6)
    assert pb.metadata["best_known_cost"] == pytest.approx(1.803391e04, rel=1e-6)


# Regression tests of the review of the first version.


def test_importing_the_benchmarks_does_not_need_numpy():
    """NumPy is not a required dependency of piazzi: only the BAL problems read their data with it."""
    code = (
        "import sys\n"
        "sys.modules['numpy'] = None  # makes `import numpy` raise ImportError\n"
        "import piazzi.benchmark as b\n"
        "assert b.get_problem('mgh.pb3').n == 2\n"
        "assert b.get_problem('scipy.rosen').n == 2\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_the_data_folder_does_not_depend_on_the_working_directory(monkeypatch, tmp_path):
    """An installed piazzi must not write ``data/downloads`` into the folder that the user runs Python from,
    nor into another project's ``data/`` that has a ``README.md``."""
    from piazzi.benchmark import _data

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "README.md").write_text("another project's data")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PIAZZI_DATA_DIR", raising=False)
    monkeypatch.setattr(_data, "_checkout_root", lambda: None)  # not running from a clone of the repository
    folder = _data.data_dir()
    assert tmp_path not in (folder, *folder.parents)
    assert "piazzi" in folder.parts
    monkeypatch.setenv("PIAZZI_DATA_DIR", str(tmp_path / "mine"))
    assert _data.data_dir() == tmp_path / "mine"


def test_the_data_folder_of_a_clone_is_data_downloads(monkeypatch, tmp_path):
    from piazzi.benchmark import _data

    monkeypatch.delenv("PIAZZI_DATA_DIR", raising=False)
    monkeypatch.setattr(_data, "_checkout_root", lambda: tmp_path)
    assert _data.data_dir() == tmp_path / "data" / "downloads"


def test_the_checkout_root_is_this_repository():
    from piazzi.benchmark import _data

    root = _data._checkout_root()
    assert root is not None  # the tests run from a clone
    assert (root / "data" / "README.md").exists()


def test_bal_blocks_have_a_group_for_every_camera_even_unobserved_ones():
    """The number of cameras comes from the data, not from the largest camera index that an observation uses."""
    import numpy as np

    from piazzi.benchmark import _bal

    n_cameras, n_points = 3, 2  # camera 2 observes nothing
    camera_indices, point_indices = np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])
    _, camera_block = _bal.camera_manifold(n_cameras, n_points)
    blocks = _bal.make_blocks(camera_block, n_cameras, n_points, camera_indices, point_indices, np.zeros((4, 2)))
    assert blocks.manifold.ambient_size == 19 * n_cameras + 3 * n_points


def test_rosen_is_evaluated_on_a_grid_like_scipys():
    pb = piazzi.benchmark.get_problem("scipy.rosen")
    X, Y = torch.meshgrid(torch.linspace(-2, 2, 7), torch.linspace(-1, 3, 5), indexing="xy")
    Z = pb.objective(torch.stack([X, Y]))
    assert Z.shape == X.shape
    assert torch.allclose(Z, (1 - X) ** 2 + 100 * (Y - X**2) ** 2)
    assert pb.objective(pb.x0).shape == ()
    scipy_optimize = pytest.importorskip("scipy.optimize")
    assert Z.numpy() == pytest.approx(scipy_optimize.rosen(torch.stack([X, Y]).numpy()))


def test_an_alias_that_fixes_parameters_takes_none():
    """``mgh.pb1`` is Rosenbrock with n = 2: ``get_problem("mgh.pb1", n=10)`` must not return another problem under
    the name of problem 1 of the family."""
    pb = piazzi.benchmark.get_problem("mgh.pb1")
    assert (pb.name, pb.n, pb.metadata["parameters"]) == ("scipy.rosen", 2, {"n": 2})
    with pytest.raises(ValueError, match=r"alias of 'scipy.rosen' with n=2: it takes no parameters"):
        piazzi.benchmark.get_problem("mgh.pb1", n=10)
    assert piazzi.benchmark.get_problem("scipy.rosen", n=10).metadata["parameters"] == {"n": 10}


def test_the_parameters_of_a_problem_are_in_its_metadata():
    assert piazzi.benchmark.get_problem("scipy.bvp", grid=4).metadata["parameters"] == {"grid": 4}
    assert piazzi.benchmark.get_problem("scipy.broyden_tridiagonal", n=7).metadata["parameters"] == {"n": 7}


def test_the_scipy_test_problems_have_their_known_solutions():
    trivial = piazzi.benchmark.get_problem("scipy.trivial")
    assert trivial.fun is not None
    assert trivial.x_star is not None
    assert 0.5 * trivial.fun(trivial.x_star).square().sum().item() == trivial.optimal_cost
    cropped = piazzi.benchmark.get_problem("scipy.rosen_cropped")
    assert cropped.fun is not None
    assert cropped.fun(torch.ones(2, dtype=torch.float64)).shape == (1,)  # m < n
    square = piazzi.benchmark.get_problem("scipy.square", n=3)
    assert not square.is_least_squares
    assert square.objective(square.x0).item() == pytest.approx(3 * 0.01)
    rosen = piazzi.benchmark.get_problem("scipy.rosen", n=10)
    assert len(rosen.starts) == 5
    assert [rosen.starts[k].tolist() for k in range(3)] == [[f * v for v in (-1.2, 1.0)] * 5 for f in (1, 10, 100)]
    assert rosen.starts[3].tolist() == [-2.0, 1.0] * 5  # SciPy's start
    assert rosen.starts[4].abs().max() == 0  # the origin


def test_the_notebook_helpers_apply_the_shared_defaults():
    pytest.importorskip("matplotlib")
    pytest.importorskip("IPython")
    import matplotlib.pyplot as plt

    from piazzi.benchmark import notebook

    previous_dtype, previous_rc = torch.get_default_dtype(), plt.rcParams.copy()
    try:
        notebook.setup(figsize=(7, 3), legend_fontsize=None, labelsize=9, dtype=torch.float32)
        assert torch.get_default_dtype() == torch.float32
        assert tuple(plt.rcParams["figure.figsize"]) == (7, 3)
        assert plt.rcParams["axes.labelsize"] == 9
        assert plt.rcParams["legend.fontsize"] == previous_rc["legend.fontsize"]  # None leaves the default
    finally:
        torch.set_default_dtype(previous_dtype)
        plt.rcParams.update(previous_rc)
    assert isinstance(notebook.SMOKE, bool)


def test_parameter_digits_at_a_zero_minimiser_use_the_absolute_error():
    """The relative error is 0/0 at an entry of x_star that is zero: an exact solution must still have 11 digits."""
    pb = piazzi.benchmark.get_problem("scipy.trivial_2d")  # x_star = (0, 0)
    assert pb.x_star is not None
    assert pb.parameter_digits(pb.x_star) == 11.0
    assert pb.parameter_digits(pb.x_star + 1e-6) == pytest.approx(6.0)
    assert pb.parameter_digits(torch.full_like(pb.x_star, math.nan)) == 0.0
