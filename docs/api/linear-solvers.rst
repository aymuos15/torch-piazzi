Linear solvers
==============

.. currentmodule:: piazzi

The ``linear_solver`` argument of :func:`gauss_newton` (and :func:`least_squares`): how each
damped system is solved, as a function or by name (``"dense"``, ``"cg"`` or ``"qr"``). See the
:doc:`sparse problems guide <../guide/sparse>`.

.. autofunction:: dense_solver
.. autofunction:: cg_solver
.. autofunction:: qr_solver

.. py:data:: LinearSolver

   Signature of a linear solver for :func:`gauss_newton`: ``solver(model, damping) -> d``
   solves ``(H + diag(damping)) d = -g`` for a :class:`LocalQuadraticModel` ``model``, with
   ``model.H`` of shape ``(n, n)`` (dense, or sparse COO or CSR), and ``model.g``, ``damping`` and
   ``d`` of shape ``(n,)``. A solver may carry a ``requires`` attribute, a set of what it needs from the
   model (``"J"`` for :func:`qr_solver`): a model that does not provide it makes the solve raise a
   :class:`ValueError`. A model that has the Jacobian provides ``"J"`` and ``"H"``, one that has only the
   normal equations provides ``"H"``.
