# Manifolds: poses and rotations

Pass `manifold=` to {func}`~piazzi.least_squares`, {func}`~piazzi.gauss_newton`, {func}`~piazzi.lbfgs` or {func}`~piazzi.minimize` to keep `x` on a constrained set, as Ceres Solver's [`Manifold`](https://ceres-solver.readthedocs.io/latest/nnls_modeling.html#manifold) does. A manifold supplies `plus(x, delta)`, which moves `x` by a tangent vector. The solver takes its Jacobian or gradient with respect to `delta` at zero, by autodiff through `plus`, and applies each step as `x <- plus(x, step)`. A 4 x 4 pose therefore gives 6 Jacobian columns, and every iterate stays a rigid transform.

| Manifold | Stored as | Tangent | Notes |
|---|---|---|---|
| {class}`~piazzi.Euclidean` | any tensor | same size | The default behaviour; a shape is only needed inside `Product`. |
| {class}`~piazzi.Subset` | vector | free entries | Holds some entries fixed, like Ceres's `SubsetManifold`. |
| {class}`~piazzi.SO3` | 3 x 3 rotation | 3 | `R @ so3_exp(w)` (body frame), or `so3_exp(w) @ R` with `side="left"`. |
| {class}`~piazzi.SE3` | 4 x 4 rigid transform | 6, `(rho, omega)` | `retraction="exp"` uses the true SE(3) exponential (a screw motion). `pivot` sets the point that rotations turn about. |
| {class}`~piazzi.Product` | flat vector | sum | Use `M.join(...)` to build `x0` and `M.split(x)` to unpack it, for example a pose plus camera intrinsics. |

After composing, {class}`~piazzi.SO3` and {class}`~piazzi.SE3` re-orthonormalise the rotation with one Newton-Schulz step of the polar decomposition, `R <- R - 0.5 R (R^T R - I)` (written so that the correction, a small matrix, is computed almost without rounding). Without it, the rounding errors of the matrix products accumulate: after 10,000 float32 updates a rotation was about 1e-5 off orthogonal, enough for slightly non-rigid cameras to fit bundle-adjustment data better than any rigid ones. With it, the error stays at the level of a single update (about 1e-7 in float32). The step squares the distance to SO(3) and leaves the derivative of `plus` at `delta = 0` unchanged, at the cost of two 3 x 3 products. It corrects rounding, not arbitrary matrices, so the solvers first move `x0` to the nearest rotation with the manifold's `project` method (Newton's iteration for the polar decomposition, which converges from any matrix with a positive determinant). This matters when `x0` is only roughly a rotation, for example a float32 result refined in float64, which is orthogonal only to about 1e-7: without it, a starting matrix that fits the data better than any rotation was reported as converged although it is not a rotation. A rotation that is already orthogonal to working precision is left unchanged, and a matrix with a negative determinant (a reflection) raises `ValueError`.

The manifolds also provide `minus(y, x)`, which inverts `plus`. The solvers don't use it, but it measures errors between points. {func}`~piazzi.so3_exp`, {func}`~piazzi.so3_log`, {func}`~piazzi.se3_exp`, {func}`~piazzi.se3_log` and {func}`~piazzi.so3_hat` work on batches, with finite derivatives in forward and reverse mode, including at the identity and near a half-turn.

## Rigid registration

```python
P, Q = ...  # matching 3D points, Q ~ R @ p + t
res = piazzi.least_squares(
    lambda T: P @ T[:3, :3].T + T[:3, 3] - Q, torch.eye(4), manifold=piazzi.SE3(pivot=P.mean(0)), max_step=1e3
)
res.x  # a 4 x 4 rigid transform
```

**Set the pivot for registration.** Put `pivot` at the centre of the object. If the object sits far from the origin, a rotation about the origin also moves it a long way. Rotation and translation are then strongly coupled and Gauss-Newton crawls. In the tests, a point set 140 units from the origin converges in 5 Gauss-Newton iterations with the pivot at its centre, and has not converged after 10 without it.

**Scale the tangent coordinates when they have different units.** The first three tangent coordinates of `SE3` are a translation, in the units of `x`, and the last three a rotation in radians. For an object 100 units from the pivot, a radian moves it 100 times more than a unit of translation, so the cost is badly scaled in these coordinates. Gauss-Newton steps are not affected (they carry the curvature), but L-BFGS starts from an identity Hessian, Levenberg-Marquardt damps with the identity, and `max_step`, `step_tol` and the step of {func}`~piazzi.finite_difference` are all measured in tangent coordinates. Give the solver an `x_scale`, as in SciPy's {func}`scipy.optimize.least_squares`: the size of a unit change of each coordinate, so that the solver works in `y = x / x_scale`:

```python
scale = torch.tensor([100.0] * 3 + [1.0] * 3)  # a unit of y: 100 units of translation, or 1 radian
res = piazzi.minimize(cost, torch.eye(4), "lbfgs", manifold=piazzi.SE3(pivot=P.mean(0)), x_scale=scale)
```

`x_scale` is accepted by {func}`~piazzi.least_squares`, {func}`~piazzi.lbfgs`, {func}`~piazzi.bfgs`, {func}`~piazzi.minimize` (with `method="lbfgs"` or `"bfgs"`) and {func}`~piazzi.finite_difference` (give it the same value as the solver), with or without a manifold: on a plain vector it scales the variables. The objective, the callbacks and the result see `x` itself; the solution is the same, only the path to it changes. For a {class}`~piazzi.Product`, give one entry per tangent coordinate of all the blocks, in order (for example 7 for an `SE3` pose and one `Euclidean(1)` factor). In the tests (60 points about 100 units from the pivot, L-BFGS with an Armijo line search) the scale reduces the value-and-gradient evaluations from 37 to 8 in float64 and from 40 to 9 in float32. `max_step`, `step_tol` and `gtol` are then measured in the scaled coordinates (a scale of 100 on a translation of 100 units is a step of 1, and the gradient with respect to `y` is 100 times larger), so values chosen for unscaled coordinates may need adjusting. This is also how to give rotation and translation separate limits: a scalar cap or tolerance `t` limits coordinate `i` to `t * x_scale[i]` in `x`, so with the scale above `max_step=0.1` caps a step at 10 units of translation and 0.1 rad of rotation, and `step_tol` stops on the same proportions. The ratio between the limits is the ratio of the scales, so it follows from the conditioning of the problem rather than being set separately. SciPy's `x_scale="jac"` is `damping="marquardt"` here. A good scale is the ratio of the sensitivities of the cost to a unit of each coordinate (here, the distance of the data from the pivot), which you can estimate from the columns of the Jacobian at the start.

**Set `max_step` for the problem's units.** It caps every tangent component, so it applies to radians and translation units alike. Its default of 1 can slow down a large translation.

## Design choices

Two choices matter most in practice for pose problems:

- **Which point rotations are about.** Ceres's quaternion manifold and PyPose perturb on the left (about the world origin); for an object far from the origin a small rotation then also moves it a long way, which couples rotation and translation. {class}`~piazzi.SE3` perturbs on the right by default and takes a `pivot`.
- **Decoupled vs screw retraction, and SE(3) vs `Product(SO3, R^3)`.** All of these describe the same set of poses, so they share minimisers. The decoupled and screw retractions have identical derivatives at `delta = 0`, so they give the same Gauss-Newton step and differ only in the curve along which it is applied. A product with a world-frame translation has a Jacobian that differs by an invertible linear map; Gauss-Newton steps are invariant to that, but Levenberg-Marquardt damping, L-BFGS scaling and `max_step` are not. The decoupled update (`rho` added as a body-frame translation) is the simpler default; the true SE(3) exponential is available as `retraction="exp"`.

The design follows Ceres's `Manifold`, which keeps parameters as plain tensors. The [`_manifolds.py`](https://github.com/cai4cai/torch-piazzi/blob/main/src/piazzi/_manifolds.py) module docstring compares it with Ceres, [PyPose](https://github.com/pypose/pypose) and [GeoTorch](https://github.com/lezcano/geotorch), and [`tests/test_ceres_manifolds.py`](https://github.com/cai4cai/torch-piazzi/blob/main/tests/test_ceres_manifolds.py) ports Ceres's manifold and rotation tests.

## Writing your own manifold

Subclass {class}`~piazzi.Manifold`, set `ambient_shape` (the shape a point is stored in, or `None` for any shape) and implement `tangent_size(x)` and `plus(x, delta)`; `minus(y, x)` is optional. The solvers only need `plus` and its derivative at `delta = 0`, which they take by autodiff, so `plus` must be differentiable in forward mode (`torch.func.jacfwd`).

Optionally override `entry_scale(x)`, the size each entry of a point is computed at. The solvers treat a change of a few units in the last place of it as rounding noise when they decide that a Newton-like step no longer moves `x`. The default, `|x|`, suits independent coordinates; {class}`~piazzi.SO3` and {class}`~piazzi.SE3` use 1 for rotation-matrix entries, whose rows have norm 1.

Override `project(x)` if your `plus` corrects the point (as {class}`~piazzi.SO3` re-orthonormalises it): the solvers call it once on `x0`, before evaluating anything, so that the first step does not make an unpredicted jump onto the manifold. It receives a point, flattened or in `ambient_shape`, or a batch of shape `(n, *ambient_shape)` (from {class}`~piazzi.ResidualBlocks`), and must return a point already on the manifold unchanged, bit for bit. The default returns `x`.
