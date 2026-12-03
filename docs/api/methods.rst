Method-specific solvers
=======================

.. currentmodule:: piazzi

The algorithms behind the :doc:`high-level interfaces <interfaces>`, with every setting
exposed. :func:`least_squares` runs :func:`gauss_newton` (or :func:`dogleg` or :func:`trf`
with ``method="dogleg"`` or ``"trf"``) and passes its other keyword arguments through. :func:`minimize` runs :func:`lbfgs` by default (or :func:`bfgs` with ``method="bfgs"``) and passes its
``options`` to it. ``method="hzcg"`` runs :func:`hzcg`, Hager-Zhang nonlinear conjugate
gradients (with a :class:`torch.optim.Optimizer` class as ``method``, it runs that
optimiser instead). Call these directly to use one method without going through the interface
and with every setting. To choose the method by name for a system that you assemble yourself (for
example a sparse ``J^T J``), use :func:`least_squares_system`.

.. autofunction:: gauss_newton
.. autofunction:: levenberg_marquardt
.. autofunction:: dogleg
.. autofunction:: trf
.. autofunction:: lbfgs
.. autofunction:: bfgs
.. autofunction:: hzcg
.. autofunction:: residual_model

For problems whose residuals each depend on a few small blocks of the parameters (bundle adjustment, pose graphs), :class:`ResidualBlocks` assembles the sparse normal equations from the residual of one observation:

.. autoclass:: ResidualBlocks
   :members: system, value, manifold


The solvers take a ``system`` that returns a :class:`LocalQuadraticModel` (or the equivalent tuple):

.. autoclass:: LocalQuadraticModel
   :members: from_normal, from_jacobian, from_operator, diag, matvec, capabilities
