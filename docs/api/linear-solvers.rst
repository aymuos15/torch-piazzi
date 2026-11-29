Linear solvers
==============

.. currentmodule:: piazzi

The ``linear_solver`` argument of :func:`gauss_newton` (and :func:`least_squares`): how each
damped normal-equations system is solved. See the :doc:`sparse problems guide
<../guide/sparse>`.

.. autofunction:: dense_solver
.. autofunction:: cg_solver

.. py:data:: LinearSolver

   Signature of a linear solver for :func:`gauss_newton`: ``solver(model, damping) -> d``
   solves ``(H + diag(damping)) d = -g`` for a :class:`LocalQuadraticModel` ``model``, with
   ``model.H`` of shape ``(n, n)`` (dense, or sparse COO or CSR), and ``model.g``, ``damping`` and
   ``d`` of shape ``(n,)``.
