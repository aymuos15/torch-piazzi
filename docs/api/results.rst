Results and callbacks
=====================

.. currentmodule:: piazzi

Single-problem solvers return an :class:`OptimizeResult` and pass an :class:`IterationInfo`
to ``callback`` after every iteration. :func:`print_progress` is a ready-made callback
that prints them. :func:`least_squares_batched` has separate types with per-problem fields.

.. autoclass:: OptimizeResult
   :no-members:

.. autoclass:: IterationInfo
   :no-members:

.. autoclass:: BatchedOptimizeResult
   :no-members:

.. autoclass:: BatchedIterationInfo
   :no-members:

.. autofunction:: print_progress
