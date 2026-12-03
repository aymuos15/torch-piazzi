# `torch.optim` optimisers

{func}`piazzi.minimize` also runs any {class}`torch.optim.Optimizer` subclass: pass the class as `method` and its constructor arguments in `options`, alongside piazzi's `max_iter`, `step_tol` and, for LBFGS, `max_eval`. The result is the usual {class}`~piazzi.OptimizeResult`, with the optimiser itself in `result.raw`.

```python
res = piazzi.minimize(fun, x0, method=torch.optim.LBFGS, options={"line_search_fn": "strong_wolfe"})
res = piazzi.minimize(fun, x0, method=torch.optim.Adam, options={"lr": 1e-2, "max_iter": 1000})
```

The result is the best point evaluated (`x`, `fun` and `aux`), not necessarily the last iterate: Adam, SGD and Rprop are not monotone, and a run can pass through a much better point than the one it ends at. Finding it costs no extra evaluation, and a point with a non-finite value is never returned. `callback` still sees the current iterate in `info.x` and `info.fun`, and the value of the best point so far in `info.best_fun`, for plots. If a stopping test (`step_tol`, an LBFGS tolerance) is met at a last iterate that is not the best point, `converged` is `False` and the message says so when the best point is further from the last iterate than the test's own tolerance (`step_tol`, `tolerance_change`), since the returned point is then not the one that was tested.

Each iteration is one optimiser step, so `callback` sees every iterate. {class}`torch.optim.LBFGS` runs one L-BFGS iteration per step, with `max_iter`, `max_eval` and its `tolerance_grad` / `tolerance_change` tests applied to the whole run: it takes exactly the same path as a single upstream `step(closure)` with the same settings. Evaluations are memoised, so the point the strong-Wolfe line search accepts is not evaluated a second time at the start of the next step.

A non-finite value or gradient (a correlation of a constant image, say) is treated as an uphill step. Torch's own strong-Wolfe line search raises an `IndexError` on NaN, so the objective passed to it reports a large finite value and a zero gradient there, and the line search shrinks the step and goes on. A run that ends on a non-finite point (the optimisers without a line search can step onto one) stops with the message `"non-finite value"`, and one whose line search gives up without moving with `"line search failed: non-finite value"`, both with `converged=False` and the best point so far. Neither returns a non-finite point. An exception raised by the optimiser after it met a non-finite point (torch's search can fail on one) ends the run the same way, with its message; any other exception, and every one raised by your function, propagates. A wrong option, say, is an error and not a result.

`torch.optim` has neither `x_scale` nor manifolds of its own, so the wrapper changes the variables the optimiser sees (see [Third-party backends](manifolds.md#third-party-backends)). With `x_scale=` alone, it works in `y = x / x_scale`, an exact change of variables. With `manifold=`, it works in the tangent coordinates `delta` of a chart fixed at `x0`, `x = manifold.plus(x0, delta)`, reliable only near `x0`, so suited to local fits. The objective, callbacks and `result.x` see `x`; `result.raw` holds the optimiser and its own variables. Bounds are not supported by this backend.

The {doc}`Rosenbrock notebook <../examples/rosenbrock>` compares piazzi's L-BFGS with PyTorch's, with and without the strong-Wolfe line search.
