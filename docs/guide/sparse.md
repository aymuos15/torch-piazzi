# Large sparse problems

`system(x)` may return `H` as a sparse COO or CSR tensor, as in bundle adjustment, where `JᵀJ` has millions of entries but is 99.7 % zeros. {func}`~piazzi.gauss_newton` then needs only the diagonal of `H` and products with it. The `linear_solver` argument chooses how the damped system `(H + diag(damping)) d = -g` is solved:

| Linear solver | Notes |
|---|---|
| {func}`piazzi.dense_solver` | Direct `torch.linalg.solve`. This is the default for a dense `H`. |
| {func}`piazzi.cg_solver` | Preconditioned conjugate gradients from [torchsparsegradutils](https://github.com/cai4cai/torchsparsegradutils). This is the default for a sparse `H`. It accepts your own preconditioner, for example block-Jacobi. It is an optional dependency: `pip install "piazzi[sparse]"`. |
| {func}`piazzi.qr_solver` | QR of the Jacobian instead of the normal equations, so that `JᵀJ` is never formed and the condition number is not squared. It needs a dense `J`, which {func}`piazzi.least_squares` gives it (`linear_solver="qr"`, or {func}`piazzi.LocalQuadraticModel.from_jacobian` in your own system); with a `(loss, g, H)` system it raises a `ValueError`. It is for ill-conditioned problems, not large sparse ones (see below). |
| any `solver(model, damping) -> d` | See {data}`piazzi.LinearSolver`. For example a Schur-complement solver that eliminates the points in bundle adjustment. |

For a solver that works on the Jacobian, `system(x)` returns a {class}`~piazzi.LocalQuadraticModel` built with `from_jacobian(loss, r, J)` (the weighted residuals and Jacobian for a robust loss) instead of the tuple; `H` is then only formed if a solver reads it. A system that creates new tensors at every call, such as the sparse `H` here, saves a copy of `H` by returning a `LocalQuadraticModel(loss, g, H)`, which the solver keeps without copying (a tuple is copied, since a system may reuse its buffers): do not modify those tensors afterwards.

`damping="marquardt"` (see {doc}`solvers`) is usually needed on these problems, whose parameters have very different scales.

The {doc}`bundle adjustment notebook <../examples/bundle_adjustment>` builds per-observation Jacobians with `vmap(jacfwd)` through the camera poses' manifold, assembles a sparse `JᵀJ`, and compares the CG solver with a Schur complement written as a custom `linear_solver`, on the CPU and on a GPU.
