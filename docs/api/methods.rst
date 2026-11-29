Method-specific solvers
=======================

.. currentmodule:: piazzi

The algorithms behind the :doc:`high-level interfaces <interfaces>`, with every setting
exposed. :func:`least_squares` runs :func:`gauss_newton` (or :func:`dogleg` or :func:`trf`
with ``method="dogleg"`` or ``"trf"``) and passes its other keyword arguments through. :func:`minimize` runs :func:`lbfgs` by default (or :func:`bfgs` with ``method="bfgs"``) and passes its
``options`` to it (with a :class:`torch.optim.Optimizer` class as ``method``, it runs that
optimiser instead). Call these directly when you build the normal equations yourself (for
example a sparse ``J^T J``), or to use one method without going through the interface.

.. autofunction:: gauss_newton
.. autofunction:: levenberg_marquardt
.. autofunction:: dogleg
.. autofunction:: trf
.. autofunction:: lbfgs
.. autofunction:: bfgs
.. autofunction:: least_squares_system

The solvers take a ``system`` that returns a :class:`LocalQuadraticModel` (or the equivalent tuple):

.. autoclass:: LocalQuadraticModel
   :members: from_normal, to, is_finite, diag, matvec, capabilities, solve
